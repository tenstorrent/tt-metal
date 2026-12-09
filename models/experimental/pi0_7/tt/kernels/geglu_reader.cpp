// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Fused geglu from an [M, 2F] [up | gate] tensor: reader. Output tile t = (row r, col j) needs up (r, j), gate (r, F +
// j). Gate tiles first (phase 1 of compute), then up. Compile-time args: Fh (F in tiles), TensorAccessorArgs(x).
// Runtime args: x_addr, t0, n
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"

void kernel_main() {
    constexpr uint32_t Fh = get_compile_time_arg_val(0);
    constexpr auto ta_x = TensorAccessorArgs<1>();
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_up = 0, cb_gate = 1;
    const uint32_t tb = get_tile_size(cb_up);
    const auto acc = TensorAccessor(ta_x, x_addr, tb);
    cb_reserve_back(cb_gate, n);
    uint32_t pg = get_write_ptr(cb_gate);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t t = t0 + i, r = t / Fh, j = t % Fh;
        noc_async_read_page(r * 2 * Fh + Fh + j, acc, pg + i * tb);
    }
    noc_async_read_barrier();
    cb_push_back(cb_gate, n);
    cb_reserve_back(cb_up, n);
    uint32_t pu = get_write_ptr(cb_up);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t t = t0 + i, r = t / Fh, j = t % Fh;
        noc_async_read_page(r * 2 * Fh + j, acc, pu + i * tb);
    }
    noc_async_read_barrier();
    cb_push_back(cb_up, n);
}
