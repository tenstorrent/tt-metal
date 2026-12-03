// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC statistics, finish (mhc_stats.py): per row tile, the NQ chunks' partial tiles summed in chunk order (fp32
// unpack-to-dest copies, fp32 SFPU adds; dest slot i = partial i: 0 = sum-of-squares lanes, 1..WT = projection);
// then slot 0's 32 lanes folded pairwise as compute_sumsq.cpp (column 0 = the row's sum of squares).
// Dest: full sync (8 fp32 tiles): 0..WT accumulators, SCR = WT + 1 scratch.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_P = get_compile_time_arg_val(0);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
constexpr uint32_t NQ = get_compile_time_arg_val(2);
constexpr uint32_t U = get_compile_time_arg_val(3);
constexpr uint32_t D_ACC = 0, D_T = U;

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_P, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);

    CircularBuffer cbp(CB_P), cbo(CB_OUT);
    for (uint32_t t = 0; t < count; ++t) {
        tile_regs_acquire();
        for (uint32_t q = 0; q < NQ; ++q) {
            cbp.wait_front(U);
            for (uint32_t i = 0; i < U; ++i) {
                copy_init(CB_P);
                copy_tile(CB_P, i, q == 0 ? i : D_T);
                if (q != 0) {
                    add_binary_tile_init();
                    add_binary_tile(i, D_T, i);
                }
            }
            cbp.pop_front(U);
        }
#ifndef MHC_FIN_PARTIAL
        // sum over the 32 lanes: transpose, then fold rows pairwise (compute_sumsq.cpp)
        // (MHC_FIN_PARTIAL: no fold, the U summed tiles out as one partial: a TP device's share, summed over TP after)
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(D_ACC);
        copy_dest_values_init();
        for (uint32_t band = 0; band < 4; ++band) {
            copy_dest_rows(D_T, band, D_ACC, band + 4);  // rows 16-31 -> 0-15
        }
        add_scratch();
        copy_dest_values_init();
        copy_dest_rows(D_T, 0, D_ACC, 2);  // rows 8-15 -> 0-7
        copy_dest_rows(D_T, 1, D_ACC, 3);
        add_scratch();
        copy_dest_values_init();
        copy_dest_rows(D_T, 0, D_ACC, 1);  // rows 4-7 -> 0-3
        add_scratch();
        copy_dest_values_init();
        copy_dest_row(D_T, 0, D_ACC, 2);  // rows 2-3 -> 0-1
        copy_dest_row(D_T, 1, D_ACC, 3);
        add_scratch();
        copy_dest_values_init();
        copy_dest_row(D_T, 0, D_ACC, 1);  // row 1 -> 0
        add_scratch();
        transpose_dest_init<true, true>();
        transpose_dest<true, true>(D_ACC);
#endif
        tile_regs_commit();
        tile_regs_wait();
        cbo.reserve_back(U);
        for (uint32_t i = 0; i < U; ++i) {
            pack_tile<true>(i, CB_OUT, i);
        }
        cbo.push_back(U);
        tile_regs_release();
    }
}
