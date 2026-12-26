// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// row_linear, compute (fp32 dest): the activation row tile times the core's weight columns, K blocks of the two halves
// in turn as they land, one accumulation. Compile-time args: 0 K tiles, 1 buffer tiles per K row. Runtime args: 0
// columns.
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"
#include "row_linear.h"

void kernel_main() {
    constexpr uint32_t half = get_compile_time_arg_val(0) / 2, width = get_compile_time_arg_val(1);
    const uint32_t columns = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(CB_X, CB_LOW, CB_OUT);
    matmul_block_init(CB_X, CB_LOW, 0, columns, 1, 1);
    cb_wait_front(CB_X, 2 * half);
    tile_regs_acquire();
    for (uint32_t k = 0; k < half; k += K_BLOCK) {
        cb_wait_front(CB_LOW, (k + K_BLOCK) * width);
        matmul_block_k(CB_X, CB_LOW, k, k * width, 0, 0, columns, 1, 1, K_BLOCK, width);
        cb_wait_front(CB_HIGH, (k + K_BLOCK) * width);
        matmul_block_k(CB_X, CB_HIGH, half + k, k * width, 0, 0, columns, 1, 1, K_BLOCK, width);
    }
    tile_regs_commit();
    tile_regs_wait();
    cb_reserve_back(CB_OUT, columns);
    for (uint32_t t = 0; t < columns; ++t) {
        pack_tile(t, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, columns);
}
