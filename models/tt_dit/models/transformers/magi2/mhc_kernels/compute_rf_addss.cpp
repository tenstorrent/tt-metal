// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 refiner residual add + row sum of squares (rf_kernels.add_sumsq, a45): per row-tile,
//     h[t, c] = x[t, c] + d[t, c]            (fp32 SFPU add; x fp32, d bf16 widened exactly)
//     acc[t, c] = sum_k h[t, 32k + c]^2       (compute_sumsq.cpp's order: multiply, then addcmul)
// then the 32 columns of acc folded pairwise as compute_sumsq.cpp (column 0 of the ss tile = the row's sum).
// The running acc goes through CB_ACC (fp32 pack / unpack-to-dest: exact) between column tiles, since every h tile
// is packed out as it is made. Dest (fp32, half sync: 4 tiles): 0 = acc, 1 = x / h, 2 = d / fold scratch.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/addcmul.h"
#include "api/compute/transpose_dest.h"
#include "api/compute/copy_dest_rows.h"
#include "api/compute/copy_dest_values.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_D = get_compile_time_arg_val(1);
constexpr uint32_t CB_ACC = get_compile_time_arg_val(2);
constexpr uint32_t CB_H = get_compile_time_arg_val(3);
constexpr uint32_t CB_SS = get_compile_time_arg_val(4);
constexpr uint32_t WT = get_compile_time_arg_val(5);
constexpr uint32_t BLOCK = get_compile_time_arg_val(6);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1, D_T = 2;

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

FORCE_INLINE void fold_lanes() {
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
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_H);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);

    CircularBuffer cbx(CB_X), cbd(CB_D), cba(CB_ACC), cbh(CB_H), cbs(CB_SS);
    for (uint32_t t = 0; t < count; ++t) {
        for (uint32_t k = 0; k < WT; k += BLOCK) {
            cbx.wait_front(BLOCK);
            cbd.wait_front(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                const bool first = (k + b) == 0;
                if (!first) {
                    cba.wait_front(1);
                }
                tile_regs_acquire();
                reconfig_data_format_srca(CB_X);
                copy_init(CB_X);
                copy_tile(CB_X, b, D_X);
                reconfig_data_format_srca(CB_D);
                copy_init(CB_D);
                copy_tile(CB_D, b, D_T);
                add_binary_tile_init();
                add_binary_tile(D_X, D_T, D_X);
                if (first) {
                    mul_binary_tile_init();
                    mul_binary_tile(D_X, D_X, D_ACC);
                } else {
                    reconfig_data_format_srca(CB_ACC);
                    copy_init(CB_ACC);
                    copy_tile(CB_ACC, 0, D_ACC);
                    addcmul_tile_init();
                    addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
                }
                tile_regs_commit();
                if (!first) {
                    cba.pop_front(1);
                }
                tile_regs_wait();
                cbh.reserve_back(1);
                pack_tile(D_X, CB_H);
                cbh.push_back(1);
                cba.reserve_back(1);
                pack_tile(D_ACC, CB_ACC);
                cba.push_back(1);
                tile_regs_release();
            }
            cbx.pop_front(BLOCK);
            cbd.pop_front(BLOCK);
        }
        cba.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(CB_ACC);
        copy_init(CB_ACC);
        copy_tile(CB_ACC, 0, D_ACC);
        fold_lanes();
        tile_regs_commit();
        cba.pop_front(1);
        tile_regs_wait();
        cbs.reserve_back(1);
        pack_tile(D_ACC, CB_SS);
        cbs.push_back(1);
        tile_regs_release();
    }
}
