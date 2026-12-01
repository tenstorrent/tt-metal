// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * LayerNorm-only Welford pre-allgather.
 * Computes E(x**2) and E(x) per row and outputs two TILE columns (x2, x).
 */

#include <cstdint>

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/compute/transpose.h"
#include "api/compute/welford.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/transpose_dest.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    uint32_t NCHt = get_arg(args::NCHt);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t W = get_arg(args::W);
    constexpr uint32_t block_size = get_arg(args::block_size);

    // True iff the factory flagged dfb::inp UnpackToDest (FP32 input + fp32_dest_acc_en).
    constexpr bool welford_unpack_fp32_active = get_arg(args::welford_unpack_fp32_active) != 0;

    DataflowBuffer dfb_inp(dfb::inp);
    DataflowBuffer dfb_out(dfb::out);
    DataflowBuffer dfb_x2(dfb::x2);  // x**2

    compute_kernel_hw_startup(dfb::inp, dfb::inp, dfb::x2);
    using recip_lut_t = std::array<uint32_t, W>;
    // recip table, read in place from the reciprocals tensor's local L1 shard
    auto p_reciprocals = LocalTensorAccessor<recip_lut_t>(tensor::recip).local_mem();
    constexpr uint32_t last_tile_rows = (W % 32) == 0 ? 32 : W % 32;

    for (uint32_t ncht = 0; ncht < NCHt; ncht++) {
        constexpr uint32_t dst0 = 0;
        constexpr uint32_t dst1 = 1;
        constexpr uint32_t dst2 = 2;

        reconfig_data_format(dfb::inp, dfb::inp);
        pack_reconfig_data_format(dfb::x2);

        tile_regs_acquire();
        uint32_t start_N = 0;
        transpose_init(dfb::inp);
        welford_init();

        // When the input DFB carries Float32 with fp32_dest_acc_en=true, the program factory sets
        // UnpackToDest for dfb::inp so transpose_tile preserves FP32 precision into DEST.
        // Its math-side init (called from transpose_init) records slots [16, 32) of the math-thread
        // replay buffer, clobbering the LREG2 / LREG3 portions of welford's recurrence (welford
        // records slots [0, 32), which is 4 LREG variants of 8 instructions each, fully unrolled).
        // welford_init<WelfordInitMode::PreserveStats>() after each transpose_tile re-records
        // all 32 slots with the welford recurrence so welford_update replays welford ops, not
        // stale transpose-dest ops. PreserveStats keeps the running mean / M2 accumulator in
        // LREG4/5, which survive transpose_dest anyway because it only uses FPU MOVs. UNPACK A
        // is left in transpose=1 by transpose_tile; welford_update is pure SFPU and does not
        // consume that state, and the next iteration's transpose_init reprograms it.
        // For bf16 input the unpack-to-DEST fp32 path is inactive: transpose_tile routes
        // through SrcA without touching the math-thread replay buffer, so the recovery is
        // gated out.
        for (uint32_t wt = 0; wt < Wt; wt += block_size) {
            dfb_inp.wait_front(block_size);
            uint32_t r;
            for (r = 0; r < block_size && wt + r < Wt - 1; r++) {
                if constexpr (welford_unpack_fp32_active) {
                    transpose_init(dfb::inp);
                }
                transpose_tile(dfb::inp, r, dst0);
                if constexpr (welford_unpack_fp32_active) {
                    welford_init<WelfordInitMode::PreserveStats>();
                }
                welford_update<W>(dst0, start_N, *p_reciprocals);
                start_N += 32;
            }
            // r == block_size: the block ran out first, and the last tile is in the next block.
            if (r < block_size && wt + r == Wt - 1) {
                // This block contains the last tile
                if constexpr (welford_unpack_fp32_active) {
                    transpose_init(dfb::inp);
                }
                transpose_tile(dfb::inp, r, dst0);
                if constexpr (welford_unpack_fp32_active) {
                    welford_init<WelfordInitMode::PreserveStats>();
                }
                welford_update_rows<W>(dst0, start_N, 0, last_tile_rows, *p_reciprocals);
            }
            dfb_inp.pop_front(block_size);
        }

        welford_finalize_to_row<W>(dst1, W - 1, *p_reciprocals);

        dfb_x2.reserve_back(2);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst1, dfb::x2);
        pack_tile(dst2, dfb::x2);
        dfb_x2.push_back(2);
        tile_regs_release();
        reconfig_data_format(dfb::x2, dfb::x2);
        pack_reconfig_data_format(dfb::out);
        transpose_init(dfb::x2);
        tile_regs_acquire();
        dfb_x2.wait_front(2);
        transpose_tile(dfb::x2, 0, dst0);
        transpose_tile(dfb::x2, 1, dst1);
        dfb_x2.pop_front(2);
        dfb_out.reserve_back(2);

        tile_regs_commit();
        tile_regs_wait();
        pack_tile(dst0, dfb::out);
        pack_tile(dst1, dfb::out);
        dfb_out.push_back(2);
        tile_regs_release();
    }
}
