// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker writer (RISCV_0 / NoC1).
//
// 1. stats rows: the row's 1/RMS tile (ex2pe after the column broadcast, fp32) goes into the cb_rinv page `slot` of
//    every normalize worker whose range covers the row (cb_rinv sits at the same L1 address on every worker: every
//    worker declares the same CB set), then one increment of that worker's rinv semaphore (after the write barrier,
//    so the tile is in place when the increment lands).
// 2. normalize range: output tiles written in place: flattened gathered tile index == output page.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t cb_ex2pe = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rinv = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t GWt = get_compile_time_arg_val(3);
    constexpr uint32_t norm_block = get_compile_time_arg_val(4);
    constexpr uint32_t sem_rinv = get_compile_time_arg_val(5);
    constexpr auto out_args = TensorAccessorArgs<6>();

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t n_stats_rows = get_arg_val<uint32_t>(a++);
    const uint32_t norm_start = get_arg_val<uint32_t>(a++);
    const uint32_t norm_count = get_arg_val<uint32_t>(a++);
    // then per stats row: n_targets, n_targets x (x << 16 | y << 8 | slot)

    // ---------------------------------------------------------------- 1. ship each row's 1/RMS
    if (n_stats_rows > 0) {
        MaybeDeviceZoneScope("AGR-WR-RINV");
        const uint32_t rinv_base = get_write_ptr(cb_rinv);  // never moved on this RISC: the CB's base address
        const uint32_t f32_tile = get_tile_size(cb_ex2pe);
        const uint32_t sem_addr = get_semaphore(sem_rinv);
        for (uint32_t s = 0; s < n_stats_rows; ++s) {
            const uint32_t n_targets = get_arg_val<uint32_t>(a++);
            cb_wait_front(cb_ex2pe, 1);
            const uint32_t src = get_read_ptr(cb_ex2pe);
            const uint32_t first = a;
            for (uint32_t k = 0; k < n_targets; ++k) {
                const uint32_t e = get_arg_val<uint32_t>(a++);
                const uint32_t x = e >> 16, y = (e >> 8) & 0xff, slot = e & 0xff;
                noc_async_write(src, get_noc_addr(x, y, rinv_base + slot * f32_tile), f32_tile);
            }
            noc_async_write_barrier();
            for (uint32_t k = 0; k < n_targets; ++k) {
                const uint32_t e = get_arg_val<uint32_t>(first + k);
                noc_semaphore_inc(get_noc_addr(e >> 16, (e >> 8) & 0xff, sem_addr), 1);
            }
            cb_pop_front(cb_ex2pe, 1);
        }
    }

    // ---------------------------------------------------------------- 2. normalized tiles
    if (norm_count > 0) {
        MaybeDeviceZoneScope("AGR-WR-OUT");
        const uint32_t tile_bytes = get_tile_size(cb_out);
        const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
        uint32_t idx = norm_start;
        const uint32_t end = norm_start + norm_count;
        while (idx < end) {
            const uint32_t row_end = (idx / GWt + 1) * GWt;
            const uint32_t seg_end = row_end < end ? row_end : end;
            for (uint32_t b = idx; b < seg_end; b += norm_block) {
                const uint32_t n = (seg_end - b) < norm_block ? (seg_end - b) : norm_block;
                cb_wait_front(cb_out, norm_block);
                uint32_t rptr = get_read_ptr(cb_out);
#ifndef AGR_ABL_NORM_DM
                for (uint32_t i = 0; i < n; ++i) {
                    noc_async_write(rptr, out.get_noc_addr(b + i), tile_bytes);
                    rptr += tile_bytes;
                }
#endif
                noc_async_write_barrier();
                cb_pop_front(cb_out, norm_block);
            }
            idx = seg_end;
        }
    }
    noc_async_atomic_barrier();
}
