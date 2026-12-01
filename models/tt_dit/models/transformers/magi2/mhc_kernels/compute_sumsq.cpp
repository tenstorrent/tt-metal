// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 row sum of squares (router_kernel.row_sumsq), all fp32 SFPU arithmetic on bf16 inputs (squares exact):
// per row-tile, acc[t, c] = sum_k x[t, 32k + c]^2 (multiply, then addcmul acc + x * x), then the 32 columns summed
// pairwise: acc transposed in dest (exact 32-bit transpose), rows 16-31 added onto 0-15, 8-15 onto 0-7, ... (raw row
// copies + SFPU adds), row 0 transposed back to column 0. Output tile: column 0 = sum over the row (other columns are
// not meaningful). Dest (fp32, half sync: 4 tiles): 0 = acc, 1 = x, 2 = row-copy scratch.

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
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t CB_X = get_compile_time_arg_val(0);
constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
constexpr uint32_t WT = get_compile_time_arg_val(2);
constexpr uint32_t BLOCK = get_compile_time_arg_val(3);
constexpr uint32_t ONE = 0x3F800000u;
constexpr uint32_t D_ACC = 0, D_X = 1, D_T = 2;

FORCE_INLINE void add_scratch() {
    add_binary_tile_init();
    add_binary_tile(D_ACC, D_T, D_ACC);
}

}  // namespace

void kernel_main() {
    compute_kernel_hw_startup(CB_X, CB_OUT);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t count = MHC_TOTAL / MHC_NCORES + (core_i < MHC_TOTAL % MHC_NCORES ? 1 : 0);

    CircularBuffer cbx(CB_X), cbo(CB_OUT);
    for (uint32_t t = 0; t < count; ++t) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < WT; k += BLOCK) {
            cbx.wait_front(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                copy_tile_to_dst_init_short(CB_X);
                copy_tile(CB_X, b, D_X);
                if (k + b == 0) {
                    mul_binary_tile_init();
                    mul_binary_tile(D_X, D_X, D_ACC);
                } else {
                    addcmul_tile_init();
                    addcmul_tile<DataFormat::Float32>(D_ACC, D_X, D_X, D_ACC, ONE);
                }
            }
            cbx.pop_front(BLOCK);
        }
        // sum over the 32 columns: transpose, then fold rows pairwise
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
        tile_regs_commit();
        tile_regs_wait();
        cbo.reserve_back(1);
        pack_tile(D_ACC, CB_OUT);
        cbo.push_back(1);
        tile_regs_release();
    }
}
