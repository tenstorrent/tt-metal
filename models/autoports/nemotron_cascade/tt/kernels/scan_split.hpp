// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The state, gated readout and exponential factors use the SFPU in FP32.
// Form compensated operands immediately before each small FPU product.
// Each high/low pair occupies two adjacent BF16 circular buffers.
inline void split_operand(uint32_t src, uint32_t base, uint32_t high, uint32_t n) {
    cb_reserve_back(high, n);
    cb_reserve_back(high + 1, n);
    reconfig_data_format_srca(src);
    copy_init(src);
    pack_reconfig_data_format(high);
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        copy_tile(src, base + i, 0);
        MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, split_mamba_row, (8), 0, VectorMode::RC));
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, high);
        pack_tile(1, high + 1);
        tile_regs_release();
    }
    cb_push_back(high, n);
    cb_push_back(high + 1, n);
    cb_wait_front(high, n);
    cb_wait_front(high + 1, n);
}

inline void retire_operands(uint32_t high, uint32_t n) {
    cb_pop_front(high, n);
    cb_pop_front(high + 1, n);
}

__attribute__((noinline, noclone)) void compensated_product(
    uint32_t a, uint32_t b, uint32_t bi, uint32_t n, bool transpose, uint32_t dst) {
    reconfig_data_format<SrcOrder::Reverse>(a, b);
    matmul_init(a, b, transpose);
    for (uint32_t k = 0; k < n; ++k) {
        matmul_tiles(a, b, k, bi + k, dst);
        matmul_tiles(a + 1, b, k, bi + k, dst);
        matmul_tiles(a, b + 1, k, bi + k, dst);
        matmul_tiles(a + 1, b + 1, k, bi + k, dst);
    }
}
