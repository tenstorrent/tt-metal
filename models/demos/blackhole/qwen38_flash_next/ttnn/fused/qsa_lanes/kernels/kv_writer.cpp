// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// qsa_lanes main tail, the KV core's writer: tile row u * rows + j (lane u's row j) of the untilized [v | k] rows to
// cache row u * lane_rows + P_u + j, for the active lanes. No other cache row is touched: the rows past P_u + rows - 1
// keep their earlier content, which no sparse row names before a later pass rewrites them.
// Compile-time args: 0 lanes, 1 rows, 2 lane_rows, then TensorAccessorArgs cache, positions, active.
// Runtime args: 0 cache, 1 positions, 2 active addresses.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_rows = 29, cb_scalars = 31, row_bytes = 1024, row_pages = 16;
    constexpr uint32_t lanes = get_compile_time_arg_val(0), rows = get_compile_time_arg_val(1);
    constexpr uint32_t lane_rows = get_compile_time_arg_val(2);
    constexpr auto cache_args = TensorAccessorArgs<3>();
    constexpr auto positions_args = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    constexpr auto active_args = TensorAccessorArgs<positions_args.next_compile_time_args_offset()>();
    const auto cache = TensorAccessor(cache_args, get_arg_val<uint32_t>(0));
    const auto positions = TensorAccessor(positions_args, get_arg_val<uint32_t>(1));
    const auto active = TensorAccessor(active_args, get_arg_val<uint32_t>(2));
    const uint32_t scalars = get_write_ptr(cb_scalars);
    noc_async_read(positions.get_noc_addr(0), scalars, 128);
    noc_async_read(active.get_noc_addr(0), scalars + 128, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* position = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scalars);
    const volatile tt_l1_ptr uint32_t* on = position + 32;
    cb_wait_front(cb_rows, row_pages);
    const uint32_t src = get_read_ptr(cb_rows);
    for (uint32_t u = 0; u < lanes; ++u) {
        if (on[u] == 0) {
            continue;
        }
        const uint32_t base = u * lane_rows + position[u];
        for (uint32_t j = 0; j < rows; ++j) {
            noc_async_write(src + (u * rows + j) * row_bytes, cache.get_noc_addr(base + j), row_bytes);
        }
    }
    noc_async_write_barrier();
    cb_pop_front(cb_rows, row_pages);
}
