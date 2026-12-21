// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — compute kernel of a matmul core (one direction group, one row part i, one column part j).
//
// Per ring step t (owner block in transport order, the reader feeds its A rows) and chunk c of this core's columns:
//   DEST  = A_rows(t) @ W[:, c*nc .. +nc]                     compute_kernel_lib::matmul_block, whole K, fp32 DEST
//   DEST += I @ arrival(t, c)        (t > 0)                   the upstream chip's bf16 partial of the same tiles
//   pack bf16 -> cb_outbox (t < G-1: the port sends it on)  or  cb_final (t = G-1: this chip owns the block)
//
// HELPER BYPASS (documented, see op_design.md "API Mapping"): the arrival add is a raw ckernel::matmul_block of the
// identity tile by the arrival tiles, issued inside matmul_block's PostComputeFn hook
// (ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl:381, called after the last K-block's matmul, before the pack).
// The helper offers no other point where a second CB can be folded into the DEST accumulator, and the eltwise
// helpers (add_tiles / binary_dest_reuse, api/compute/eltwise_binary.h:52) move the fp32 partial through a 19-bit
// source register before the cross-chip add. I @ x is exact at HiFi2 and above (SrcA = arrival uses 1+8 mantissa
// bits >= bf16's 1+7; SrcB = identity is 1.0), so the add accumulates in fp32 DEST.
//
// HELPER BYPASS 2 (step 0, K-blocked on the W rounds): step 0 is a raw ckernel::matmul_block loop that holds the fp32
// DEST accumulator across the W rounds and waits for each round's K rows (cumulative cb_wait_front on cb_wgt, which
// the writer pushes round by round) between the inner-K steps, so the first piece starts when W round 0 lands instead
// of when the whole strip is resident (measured: step-0 end -4 us, whole op -4.9 us fastest chip). The helper has no
// wait point inside its inner K loop: its K-blocking (num_k_blocks > 1) releases DEST after every K block and spills
// the partial to an interm CB (reload through SrcA = tf32, or packer L1 accumulation in the pack format), which would
// change the fp32 K accumulation. The raw loop issues the helper's own calls in the helper's order
// (reconfig_data_format(in1, in0), pack_reconfig_data_format, matmul_block_init, matmul_block for k = 0 .. Kt-1,
// pack_block per subblock): the output is bit-identical to the helper's single-K-block call. Steps 1 .. G-1 (whole
// strip resident) stay on the helper.
//
// cb_wgt is chunk-major: chunk c's nc columns for k = 0 .. Kt-1 at tiles c Kt nc + k nc (the writer feeds the strip
// chunk by chunk, so step 0's chunk 0, the first piece on the links, waits for its own half of the strip only). The
// helper reads chunk c with in1 row stride nc from offset c Kt nc (In1BaseOffsetFn); C = 1 is the plain k-major strip.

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
constexpr uint32_t w_rows = get_compile_time_arg_val(13);     // K rows per W round of one chunk (the writer's push unit)
constexpr uint32_t P = mb * nc;                               // tiles per piece (one fabric packet)
constexpr uint32_t in1_subblocks = nc / sbw;
constexpr uint32_t subblocks = mb * in1_subblocks;

// first tile of K row k of chunk c in the chunk-major strip
ALWI uint32_t w_tile(uint32_t c, uint32_t k) { return c * Kt * nc + k * nc; }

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
#ifndef MRS_ABLATE_ADD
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

// In1BaseOffsetFn: chunk c reads its own block of the resident (chunk-major) W strip.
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
        nc,
        0,
        {},
        {},
        {},
        ChunkColumns{w_tile(c, 0)});
}

}  // namespace

// Step 0 (no arrival; G >= 2, so it packs to cb_outbox), K-blocked on the W rounds as they land (HELPER BYPASS 2).
ALWI void step0_kblocked() {
    {
        MaybeDeviceZoneScope("A-WAIT");
        cb_wait_front(cb_act, mb * Kt);
    }
    MaybeDeviceZoneScope("MM-PIECE");
    reconfig_data_format(cb_wgt, cb_act);  // matmul: SrcA = in1 (W), SrcB = in0 (A)
    PACK((pack_reconfig_data_format(cb_outbox)));
    ckernel::matmul_block_init(cb_act, cb_wgt, false, sbw, 1, Kt);
    uint32_t w_ready = 0;  // tiles of the strip known resident (cumulative, in push order)
    for (uint32_t c = 0; c < C; ++c) {
        for (uint32_t r = 0; r < mb; ++r) {
            for (uint32_t s = 0; s < in1_subblocks; ++s) {
                tile_regs_acquire();
                for (uint32_t k = 0; k < Kt; ++k) {
                    // the W round holding K row k of chunk c (only the first subblock of a round ever waits)
                    const uint32_t k_end = ((k / w_rows) + 1) * w_rows;
                    const uint32_t need = w_tile(c, k_end < Kt ? k_end : Kt);
                    if (need > w_ready) {
                        w_ready = need;
                        cb_wait_front(cb_wgt, w_ready);
                    }
#ifndef SKIP_COMPUTE
                    ckernel::matmul_block(cb_act, cb_wgt, r * Kt + k, w_tile(c, k) + s * sbw, 0, false, sbw, 1, Kt);
#endif
                }
                tile_regs_commit();
                cb_reserve_back(cb_outbox, sbw);
                tile_regs_wait();
                PACK((pack_reconfig_data_format(cb_outbox)));
                pack_block(0, cb_outbox, sbw);
                tile_regs_release();
                cb_push_back(cb_outbox, sbw);
            }
        }
    }
    cb_pop_front(cb_act, mb * Kt);
}

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_wgt, cb_outbox);
    CircularBuffer act(cb_act), wgt(cb_wgt), outbox(cb_outbox), fin(cb_final);

    step0_kblocked();
    {
        MaybeDeviceZoneScope("W-WAIT");
        cb_wait_front(cb_ident, 1);
        cb_wait_front(cb_wgt, Kt * nb);  // resident from here on (step 0 waited for every round; in1 NoWaitNoPop)
    }

    for (uint32_t t = 1; t < G; ++t) {
        CircularBuffer& out = (t + 1 < G) ? outbox : fin;
        {
            // Attribution only: the helper waits for the same tiles itself (and pops them); this wait just
            // separates "A not here yet" from the matmul in the profile.
            MaybeDeviceZoneScope("A-WAIT");
            cb_wait_front(cb_act, mb * Kt);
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
