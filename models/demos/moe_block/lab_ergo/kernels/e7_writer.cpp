// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E7 writer (RISCV_0, NOC 0): per row tile, multicast this core's partial (fp32 tile of per-element sums of
// squares) into slot (r * C + c) of cb_gath on every core of its group rectangle (loopback: itself included), then
// increment semaphore r on each group core. Then write y tiles from cb_out to DRAM.
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gath = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t Ht = get_compile_time_arg_val(3);
    constexpr uint32_t WB = get_compile_time_arg_val(4);
    constexpr auto y_args = TensorAccessorArgs<5>();

    uint32_t a = 0;
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrow = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncol = get_arg_val<uint32_t>(a++);
    const uint32_t c = get_arg_val<uint32_t>(a++);
    const uint32_t C = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t peers = a;  // C (x, y) pairs follow

    const auto ys = TensorAccessor(y_args, y_addr);
    constexpr uint32_t TB = 2048;
    constexpr uint32_t PB = 4096;  // fp32 partial tile
    const uint32_t gath_base = get_write_ptr(cb_gath);

    {
    DeviceZoneScopedN("E7_WR_PART");
    for (uint32_t r = 0; r < nrow; ++r) {
        cb_wait_front(cb_part, 1);
        const uint32_t src = get_read_ptr(cb_part);
        const uint32_t dst = gath_base + (r * C + c) * PB;
        const uint64_t mc = get_noc_multicast_addr(mx0, my0, mx1, my1, dst);
        noc_async_write_multicast_loopback_src(src, mc, PB, C);
        noc_async_write_barrier();
        const uint32_t sem = get_semaphore(r);
        for (uint32_t p = 0; p < C; ++p) {
            const uint32_t px = get_arg_val<uint32_t>(peers + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(peers + 2 * p + 1);
            noc_semaphore_inc(get_noc_addr(px, py, sem), 1);
        }
        cb_pop_front(cb_part, 1);
    }
    }
    DeviceZoneScopedN("E7_WR_OUT");

    for (uint32_t r = 0; r < nrow; ++r) {
        const uint32_t p0 = (row0 + r) * Ht + col0;
        for (uint32_t j0 = 0; j0 < ncol; j0 += WB) {
            const uint32_t n = (ncol - j0) < WB ? (ncol - j0) : WB;
            cb_wait_front(cb_out, n);
            uint32_t l1 = get_read_ptr(cb_out);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_write_page(p0 + j0 + k, ys, l1);
                l1 += TB;
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, n);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
