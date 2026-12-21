// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute kernel of a matmul core (one direction group, one row part i, one column part j).
//
// Per ring step t (owner block in transport order, the reader feeds its A rows) and chunk c of this core's columns:
//   DEST  = A_rows(t) @ W[:, c*nc .. +nc]                     t > 0: compute_kernel_lib::matmul_block, whole K;
//                                                             t = 0: step0_rounds (raw), K consumed per W round
//   DEST += I @ arrival(t, c)        (t > 0)                   the upstream chip's bf16 partial of the same tiles
//   pack bf16 -> cb_outbox (t < G-1: the port sends it on)  or  cb_final (t = G-1: this chip owns the block)
//
// Step 0 consumes the W strip round by round as the writer pushes it (cb_wgt is pushed once per W multicast round of
// w_rows K rows), the 1 x sbw fp32 accumulator held in DEST across the rounds, so step 0 ends one round's matmul after
// the last round lands instead of a whole-K matmul after it; steps 1 .. G-1 run the whole-K helper path on the then
// resident strip.
//
// HELPER BYPASS 2 (step 0, raw ckernel::matmul_block K loop): compute_kernel_lib::matmul_block releases DEST at every
// K-block boundary (non-last K-blocks spill the subblock to interm_buf and reload it: matmul_block_helpers.inl
// tile_regs_acquire per subblock per K-block, spill pack_block to interm), and it has no hook inside one K block's inner
// loop (PreKBlockFn / KBlockInnerDimFn / In1BaseOffsetFn are per K block). A per-round wait on cb_wgt while the fp32
// partial stays in DEST is therefore not expressible: K-blocking through the helper round-trips the partial through L1
// once per round (bf16 interm = precision loss; fp32 interm reloads through SrcA = tf32; measured +0.37 us and not
// bit-exact, perf_experiments/step0_kblocked). The raw loop is the helper's own inner loop (same matmul_block_init,
// same in0/in1 indices, same pack) with cb_wait_front(cb_wgt, rows landed) between rounds: bit-identical output.
//
// HELPER BYPASS (documented, see op_design.md "API Mapping"): the arrival add is a raw ckernel::matmul_block of the
// identity tile by the arrival tiles, issued inside matmul_block's PostComputeFn hook
// (ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl:381, called after the last K-block's matmul, before the pack).
// The helper offers no other point where a second CB can be folded into the DEST accumulator, and the eltwise
// helpers (add_tiles / binary_dest_reuse, api/compute/eltwise_binary.h:52) move the fp32 partial through a 19-bit
// source register before the cross-chip add. I @ x is exact at HiFi2 and above (SrcA = arrival uses 1+8 mantissa
// bits >= bf16's 1+7; SrcB = identity is 1.0), so the add accumulates in fp32 DEST.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp"
#include "mrs_zones.hpp"

namespace {

constexpr uint32_t cb_act = get_compile_time_arg_val(0);      // A rows of the current owner block, mb x Kt
constexpr uint32_t cb_wgt = get_compile_time_arg_val(1);      // resident W strip, Kt x nb (bf8b)
constexpr uint32_t cb_ident = get_compile_time_arg_val(2);    // one identity tile (bf16)
constexpr uint32_t cb_arrival = get_compile_time_arg_val(3);  // landed upstream partials (bf16), P tiles per piece
constexpr uint32_t cb_outbox = get_compile_time_arg_val(4);   // pieces this chip sends on (bf16)
constexpr uint32_t cb_final = get_compile_time_arg_val(5);    // this chip's own block (bf16)
constexpr uint32_t mb = get_compile_time_arg_val(6);          // tile rows per core
constexpr uint32_t nc = get_compile_time_arg_val(7);          // tile columns per chunk
constexpr uint32_t nb = get_compile_time_arg_val(8);          // tile columns per core (W row stride)
constexpr uint32_t sbw = get_compile_time_arg_val(9);         // output subblock width (subblock height 1)
constexpr uint32_t Kt = get_compile_time_arg_val(10);         // K in tiles (one K block)
constexpr uint32_t G = get_compile_time_arg_val(11);          // ring size
constexpr uint32_t C = get_compile_time_arg_val(12);          // chunks per core per step
constexpr uint32_t w_rows = get_compile_time_arg_val(13);     // K rows per cb_wgt push (one W multicast round)
constexpr uint32_t w_rounds = (Kt + w_rows - 1) / w_rows;
constexpr uint32_t P = mb * nc;                               // tiles per piece (one fabric packet)
constexpr uint32_t in1_subblocks = nc / sbw;
constexpr uint32_t subblocks = mb * in1_subblocks;

// PostComputeFn: DEST += I @ arrival for this subblock (arrival tiles are in the upstream outbox's subblock-major
// order, which is this core's pack order). Restores the matmul unpack/math state for the remaining subblocks.
struct ArrivalAdd {
    bool active = false;
    uint32_t sub = 0;
    ALWI void operator()(uint32_t /*out_subblock_num_tiles*/) {
        if (!active) {
            return;
        }
        if (sub == 0) {
            cb_wait_front(cb_arrival, P);
        }
#ifndef MRS_ABL_MATMUL
        reconfig_data_format_srca(cb_wgt, cb_arrival);
        ckernel::matmul_block_init(cb_ident, cb_arrival, false, sbw, 1, 1);
        ckernel::matmul_block(cb_ident, cb_arrival, 0, sub * sbw, 0, false, sbw, 1, 1);
        reconfig_data_format_srca(cb_arrival, cb_wgt);
        ckernel::matmul_block_init(cb_act, cb_wgt, false, sbw, 1, Kt);
#endif
        if (++sub == subblocks) {
            cb_pop_front(cb_arrival, P);
        }
    }
};

// In1BaseOffsetFn: chunk c reads columns c*nc .. +nc of the resident W strip.
struct ChunkColumns {
    uint32_t offset = 0;
    ALWI uint32_t operator()(uint32_t /*block*/) const { return offset; }
};

using compute_kernel_lib::InputPolicy;
using compute_kernel_lib::LastBlockTarget;
using compute_kernel_lib::MatmulBlockShape;
using compute_kernel_lib::NoIn0Source;
using compute_kernel_lib::NoKBlockInnerDimFn;
using compute_kernel_lib::NoPostKBlock;
using compute_kernel_lib::NoPreKBlock;
using compute_kernel_lib::OutputCBLayout;
namespace mcfg = compute_kernel_lib::matmul_config;

template <InputPolicy in0_policy>
ALWI void matmul_piece(CircularBuffer& act, CircularBuffer& wgt, CircularBuffer& out, bool with_arrival, uint32_t c) {
    compute_kernel_lib::matmul_block<
        false,
        false,
        LastBlockTarget::Out,
        OutputCBLayout::SubblockMajor,
        mcfg::InitMode::Short,
        in0_policy,
        InputPolicy::NoWaitNoPop,
        ArrivalAdd,
        NoPreKBlock,
        NoPostKBlock,
        0,
        NoKBlockInnerDimFn,
        NoIn0Source,
        ChunkColumns>(
        act,
        wgt,
        out,
        out,
        MatmulBlockShape::of(mb, in1_subblocks, 1, sbw, Kt, 1),
        ArrivalAdd{with_arrival, 0},
        {},
        nb,
        0,
        {},
        {},
        {},
        ChunkColumns{c * nc});
}

// Step 0 (no arrival): out = A_rows(0) @ W, consuming W as it lands. Per output subblock: one DEST acquire, then per
// W round wait until the round's K rows are in cb_wgt (cumulative count: nothing is popped before the call ends) and
// run its K rows; pack once after the last round. Only the first subblock waits (later ones find W resident).
ALWI void step0_rounds(uint32_t out_cb) {
    reconfig_data_format(cb_wgt, cb_act);  // matmul: SrcA = in1 (W), SrcB = in0 (A)
    PACK((pack_reconfig_data_format(out_cb)));
    ckernel::matmul_block_init(cb_act, cb_wgt, false, sbw, 1, Kt);
    cb_wait_front(cb_act, mb * Kt);
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t r = 0; r < mb; ++r) {
            for (uint32_t s = 0; s < in1_subblocks; ++s) {
                tile_regs_acquire();
                uint32_t k = 0;
                for (uint32_t round = 0; round < w_rounds; ++round) {
                    const uint32_t k_end = (round + 1) * w_rows < Kt ? (round + 1) * w_rows : Kt;
                    cb_wait_front(cb_wgt, k_end * nb);
                    for (; k < k_end; ++k) {
#ifndef MRS_ABL_MATMUL
                        ckernel::matmul_block(
                            cb_act, cb_wgt, r * Kt + k, k * nb + c * nc + s * sbw, 0, false, sbw, 1, Kt);
#endif
                    }
                }
                tile_regs_commit();
                cb_reserve_back(out_cb, sbw);
                tile_regs_wait();
                PACK((pack_reconfig_data_format(out_cb)));
                pack_block(0, out_cb, sbw);
                tile_regs_release();
                cb_push_back(out_cb, sbw);
            }
        }
    }
    cb_pop_front(cb_act, mb * Kt);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_wgt, cb_outbox);
    CircularBuffer act(cb_act), wgt(cb_wgt), outbox(cb_outbox), fin(cb_final);

    {
        MaybeDeviceZoneScope("W-WAIT");
        cb_wait_front(cb_ident, 1);  // W: step 0 waits per round; it ends with the whole strip resident
    }

    for (uint32_t t = 0; t < G; ++t) {
        CircularBuffer& out = (t + 1 < G) ? outbox : fin;
        {
            // Attribution only: the helper waits for the same tiles itself (and pops them); this wait just
            // separates "A not here yet" from the matmul in the profile.
            MaybeDeviceZoneScope("A-WAIT");
            cb_wait_front(cb_act, mb * Kt);
        }
        if (t == 0) {
            // ends with all Kt x nb W tiles waited: steps 1 .. G-1 (in1 NoWaitNoPop) find the strip resident
            MaybeDeviceZoneScope("MM-STEP0");
            step0_rounds(out.get_cb_id());
            continue;
        }
        for (uint32_t c = 0; c < C; ++c) {
            MaybeDeviceZoneScope("MM-PIECE");
            if (c + 1 < C) {
                matmul_piece<InputPolicy::WaitAndRetainOnLastBlock>(act, wgt, out, t > 0, c);
            } else {
                matmul_piece<InputPolicy::WaitAndPopPerKBlock>(act, wgt, out, t > 0, c);
            }
        }
    }

    cb_pop_front(cb_wgt, Kt * nb);
    cb_pop_front(cb_ident, 1);
}
