// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// rms_norm_ttnn's own copy of the one reduce datapath it takes that main's kernel_lib does not have
// (CHANGELOG MN.1): the AccumulateViaAdd sum of a resident block (BulkWaitBulkPop, contiguous, tile-aligned
// width, REDUCE_ROW, SUM) with the cross-call fp32 carry, and its two carry reloads (CopySeedSfpuAdd at fp32 DEST,
// CopySeedPairs at 16-bit DEST). Copied from the llk_helper_library branch's
// kernel_lib/reduce_helpers_compute.inl (detail::reduce_accumulate_via_add, the subset this fork calls), the same
// calls in the same order, so the bytes are unchanged; the ReduceTile datapath stays main's kernel_lib reduce().
//
// Per output tile (one tile-row of the block): sum its Wt width tiles into DST[0] with pairwise
// add_tiles(acc_to_dest) (an odd count seeds DST with one copy_tile), fold in the running carry of the earlier
// chunks (a later chunk), finish the within-tile 32-column sum on the SFPU (the last chunk), pack to the output CB
// (the accumulator CB itself on a non-last chunk: the RAW partial sum).

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/debug/assert.h"
#include "api/dataflow/dataflow_buffer.h"

namespace rms_norm_reduce {

// How a later chunk folds the fp32 carry (the accumulator CB's RAW partial sum) into its own sum.
//   CopySeedSfpuAdd  sum the chunk's new tiles into DST[0] (pairwise add_tiles), reload the carry into DST[1]
//                    with copy_tile and add it on the SFPU: the carry is never an FPU operand (fp32 DEST).
//   CopySeedPairs    reload the carry into DST[0] as the seed, add an odd leftover tile with a DEST-reuse add,
//                    then the rest in pairs (16-bit DEST, where the reuse is lossless).
enum class CarryReload : uint8_t { CopySeedPairs, CopySeedSfpuAdd };

// The cross-call carry of one reduce() call: the accumulator CB, this call's chunk index, whether it is the last.
struct Carry {
    uint32_t cb_accumulator;
    uint32_t iteration;
    bool last;
    CarryReload reload;
    constexpr bool is_first() const { return iteration == 0; }
    constexpr bool is_last() const { return last; }
};

// SUM over REDUCE_ROW of a resident [rows x cols] (x batches) tile block of cb_in (waited and popped whole),
// one output tile per tile-row to cb_out, the carry in carry.cb_accumulator (== cb_out).
template <uint32_t cb_in, uint32_t cb_out, bool reconfig_in, bool reconfig_out, typename PostOp>
ALWI void accumulate_via_add(uint32_t rows, uint32_t cols, uint32_t batches, Carry carry, PostOp post_op) {
    const uint32_t Ht = rows, Wt = cols, NC = batches;
    const uint32_t in_tiles = Ht * Wt * NC;
    // DST accumulation format drives the SFPU finalize (fp32 DST when fp32_dest_acc_en is on).
    constexpr DataFormat dst_fmt = DST_ACCUM_MODE ? DataFormat::Float32 : DataFormat::Float16_b;
    const uint32_t full_cnt = Wt;  // width tiles summed per output (tile-aligned: no masked last tile)
    const uint32_t n_out = Ht * NC;

    DataflowBuffer input_dfb(cb_in), output_dfb(cb_out), accum_dfb(carry.cb_accumulator);
    const bool do_finalize = carry.is_last();

    // Per-call setup, light only (the hw_configure is the kernel's one compute_kernel_hw_startup).
    if constexpr (reconfig_in) {
        reconfig_data_format(cb_in, cb_in);  // both add operands = the input CB
    }
    if constexpr (reconfig_out) {
        pack_reconfig_data_format(cb_out);
    }
    sfpu_reduce_init<PoolType::SUM, dst_fmt>();
    ASSERT(cb_in != cb_out && Ht > 0 && Wt > 0 && NC > 0);
    ASSERT(cb_in != carry.cb_accumulator);
    input_dfb.wait_front(in_tiles);

    for (uint32_t o = 0; o < n_out; ++o) {
        tile_regs_acquire();
        const uint32_t start = o * Wt;
        if (carry.is_first()) {
            // No carry yet. acc_to_dest=true throughout: a freshly acquired DST reads 0 on its first write.
            uint32_t k = 0;
            if (full_cnt & 1u) {
                copy_init(cb_in);
                copy_tile(cb_in, start, 0);
                k = 1;
            }
            add_init(cb_in, cb_in, true);
            for (; k < full_cnt; k += 2) {
                add_tiles(cb_in, cb_in, start + k, start + k + 1, 0);
            }
        } else {
            const uint32_t acc_cb = carry.cb_accumulator;
            accum_dfb.wait_front(1);
            if (carry.reload == CarryReload::CopySeedSfpuAdd) {
                {
                    uint32_t k = 0;
                    if (full_cnt & 1u) {
                        copy_init(cb_in);
                        copy_tile(cb_in, start, 0);  // DST[0] = new[0] (odd seed, fresh)
                        k = 1;
                    }
                    add_init(cb_in, cb_in, true);
                    for (; k < full_cnt; k += 2) {
                        add_tiles(cb_in, cb_in, start + k, start + k + 1, 0);
                    }
                }
                reconfig_data_format_srca(cb_in, acc_cb);
                copy_init(acc_cb);
                copy_tile(acc_cb, 0, 1);  // DST[1] = carry
                reconfig_data_format_srca(acc_cb, cb_in);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);                    // DST[0] = DST[0] + DST[1] (fp32 SFPU add)
                sfpu_reduce_init<PoolType::SUM, dst_fmt>();  // restore the reduce macro to finalize with
            } else {
                // CopySeedPairs: DST = carry, an odd leftover through one DEST-reuse add, the rest in pairs.
                reconfig_data_format_srca(cb_in, acc_cb);
                copy_init(acc_cb);
                copy_tile(acc_cb, 0, 0);
                reconfig_data_format_srca(acc_cb, cb_in);
                uint32_t k = 0;
                if (full_cnt & 1u) {
                    add_reuse_dest_init<ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_in);
                    add_reuse_dest_tiles<ckernel::EltwiseBinaryReuseDestType::DEST_TO_SRCB>(cb_in, start, 0);
                    k = 1;
                }
                add_init(cb_in, cb_in, true);
                for (; k < full_cnt; k += 2) {
                    add_tiles(cb_in, cb_in, start + k, start + k + 1, 0);
                }
            }
            accum_dfb.pop_front(1);
        }

        // The within-tile 32-column sum only on the last chunk; a non-last chunk packs the RAW partial sum.
        if (do_finalize) {
            sfpu_reduce<PoolType::SUM, dst_fmt, ReduceDim::REDUCE_ROW>(0, 1, 1);
            post_op(0);
        }

        tile_regs_commit();
        tile_regs_wait();
        output_dfb.reserve_back(1);
        pack_tile(0, cb_out);
        output_dfb.push_back(1);
        tile_regs_release();
    }
    input_dfb.pop_front(in_tiles);
}

}  // namespace rms_norm_reduce
