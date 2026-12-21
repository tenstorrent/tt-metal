// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST, half sync (subblocks of at most 4 tiles).
//
// Per entry (one bm x bn sub-block of one piece, all of K):
//   matmul_piece: raw-LLK K-blocked matmul (below) with packer L1 accumulation into ONE fp32 slot of cb_partial
//     (TileRowMajor: the slot holds the bm x bn tiles row-major, the layout the port sends and the writer stores).
//   finish_piece: the fp32 partial plus the arriving partial(s) of the same piece (bf16, from the neighbour(s)),
//     added in fp32 DEST, packed bf16 into cb_finished:
//       chain start           -> copy(partial)
//       relay / one arrival   -> add(partial, arrival)
//       owner with two (line) -> partial + arrival_e, then + arrival_w by DEST reuse
//
// The matmul leaves the packer's L1 accumulation on after the last K-block; the finish must pack plainly, so it is
// switched off between the two (a packer state reset).
//
// RAW LLK — matmul_piece bypasses compute_kernel_lib::matmul_block (capability): the helper issues one
// ckernel::matmul_block per inner-dim step with the per-tile MOP, so every output tile of every step pays a DEST offset
// write and a MOP launch (and every step the throttle check). It has no row-MOP init and no K-batched call. Here each
// (K-block, subblock) is ONE ckernel::matmul_block_k call with the Blackhole row MOP (a subblock row is one MOP; with
// one row, the DEST offset is written once and the kb MOP runs go back to back): the same MVMULs in the same order,
// bit-identical output, the helper's loop order (K-block outer, subblock inner, packer L1 acc per K-block into the
// slot). Measured (matmul_rowmop bench, one core, per entry): 6.5-7% faster on the bucket's blocks, 3-7% on every
// other plan of LOOSE_CASES. Off Blackhole the row MOP is off and the same loop runs the per-tile MOP.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "api/compute/reg_api.h"
#include "api/compute/cb_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
#include "api/debug/kernel_profiler.hpp"
// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

namespace ckl = compute_kernel_lib;

constexpr uint32_t cb_act_window = get_compile_time_arg_val(0);
constexpr uint32_t cb_weight_window = get_compile_time_arg_val(1);
constexpr uint32_t cb_partial = get_compile_time_arg_val(2);
constexpr uint32_t cb_finished = get_compile_time_arg_val(3);
constexpr uint32_t cb_arrival_e = get_compile_time_arg_val(4);
constexpr uint32_t cb_arrival_w = get_compile_time_arg_val(5);
constexpr uint32_t bm = get_compile_time_arg_val(6);
constexpr uint32_t bn = get_compile_time_arg_val(7);
constexpr uint32_t sb_h = get_compile_time_arg_val(8);
constexpr uint32_t sb_w = get_compile_time_arg_val(9);
constexpr uint32_t kb = get_compile_time_arg_val(10);
constexpr uint32_t nkb = get_compile_time_arg_val(11);
constexpr uint32_t P = get_compile_time_arg_val(12);
constexpr uint32_t num_entries = get_compile_time_arg_val(13);
static_assert(bm % sb_h == 0 && bn % sb_w == 0, "subblock must divide the block");
static_assert(P == bm * bn, "slot = block");

constexpr uint32_t ROLE_START = 0;

#ifdef ARCH_BLACKHOLE
constexpr bool kRowMop = true;
#else
constexpr bool kRowMop = false;
#endif

// matmul_piece: all K of the core's bm x bn block, packed fp32 with packer L1 accumulation into the reserved slot of
// cb_partial (TileRowMajor). K-block outer: wait the A / W windows, per subblock one matmul_block_k into half-sync
// DEST, pack the subblock's tiles to their row-major slot positions (the first K-block overwrites, the rest
// accumulate), pop the windows. The packer format is set once per piece and the L1-acc switch only where it changes.
ALWI void matmul_piece() {
    constexpr uint32_t a_blk = bm * kb;
    constexpr uint32_t w_blk = kb * bn;
    reconfig_data_format(cb_weight_window, cb_act_window);  // matmul: srcA = in1 (W), srcB = in0 (A)
    PACK((pack_reconfig_data_format(cb_partial)));
    ckernel::matmul_block_init<kRowMop>(cb_act_window, cb_weight_window, false, sb_w, sb_h, kb);
    for (uint32_t b = 0; b < nkb; ++b) {
        cb_wait_front(cb_act_window, a_blk);
        cb_wait_front(cb_weight_window, w_blk);
        if (b < 2) {
            PACK((llk_pack_reconfig_l1_acc(b)));
        }
        for (uint32_t sr = 0; sr < bm / sb_h; ++sr) {
            for (uint32_t sc = 0; sc < bn / sb_w; ++sc) {
                tile_regs_acquire();
#ifndef SKIP_COMPUTE  // MRS_ABL=nomm: the payload goes, the waits, packs and L1-acc switches stay
                ckernel::matmul_block_k<kRowMop>(
                    cb_act_window, cb_weight_window, sr * sb_h * kb, sc * sb_w, 0, false, sb_w, sb_h, kb, kb, bn);
#endif
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t r = 0; r < sb_h; ++r) {
                    for (uint32_t c = 0; c < sb_w; ++c) {
                        pack_tile<true>(r * sb_w + c, cb_partial, (sr * sb_h + r) * bn + sc * sb_w + c);
                    }
                }
                tile_regs_release();
            }
        }
        cb_pop_front(cb_act_window, a_blk);
        cb_pop_front(cb_weight_window, w_blk);
    }
}

void kernel_main() {
    using namespace ckl;
    const uint32_t half = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act_window, cb_weight_window, cb_partial);

    DataflowBuffer partial_buf(cb_partial);
    DataflowBuffer finished_buf(cb_finished), arr_e_buf(cb_arrival_e), arr_w_buf(cb_arrival_w);
    constexpr auto slot = IterationShape::tiles(P);

    for (uint32_t e = 0; e < num_entries; ++e) {
        const uint32_t word = get_common_arg_val<uint32_t>(half * num_entries + e);
        const uint32_t role = word & 0x3;
        const uint32_t arr_mask = (word >> 4) & 0x3;

        {
            MaybeDeviceZoneScope("CMP-MATMUL");
            partial_buf.reserve_back(P);
            matmul_piece();
            partial_buf.push_back(P);
            PACK((llk_pack_reconfig_l1_acc(0)));
        }

        // The finish's waits, each in its own zone (unpack: the arrival(s) landed; pack: a free finished slot), so
        // CMP-FINISH is the add alone. The helpers' own waits then return at once.
        if (role != ROLE_START && (arr_mask & 1)) {
            MaybeDeviceZoneScope("CMP-ARR-WAIT");
            cb_wait_front(cb_arrival_e, P);
        }
        if (role != ROLE_START && (arr_mask & 2)) {
            MaybeDeviceZoneScope("CMP-ARR-WAIT");
            cb_wait_front(cb_arrival_w, P);
        }
        {
            MaybeDeviceZoneScope("CMP-SLOT-WAIT");
            cb_reserve_back(cb_finished, P);
        }
        {
            MaybeDeviceZoneScope("CMP-FINISH");
            if (role == ROLE_START || arr_mask == 0) {
                copy<input(cb_partial), output(cb_finished)>(slot, partial_buf, finished_buf);
            } else if (arr_mask == 1) {
                add<input(cb_partial), input(cb_arrival_e), output(cb_finished)>(
                    slot, partial_buf, arr_e_buf, finished_buf);
            } else if (arr_mask == 2) {
                add<input(cb_partial), input(cb_arrival_w), output(cb_finished)>(
                    slot, partial_buf, arr_w_buf, finished_buf);
            } else {
                eltwise_chain(
                    slot,
                    BinaryFpu<BinaryFpuOp::Add, input(cb_partial), input(cb_arrival_e)>{partial_buf, arr_e_buf},
                    DestReuseBinary<BinaryFpuOp::Add, input(cb_arrival_w), DestReuseType::DEST_TO_SRCA>{arr_w_buf},
                    PackTile<output(cb_finished)>{finished_buf});
            }
        }
    }
}
