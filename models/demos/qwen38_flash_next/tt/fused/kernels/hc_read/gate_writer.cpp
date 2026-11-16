// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), program B, writer. A worker of stream s > 0 sends its tpc gated tiles
// into slots (s - 1) * tpc .. of its column owner's cb_sgather (the same L1 address on every worker) and raises the
// owner's sem_s; the owner (the stream-0 worker) writes the summed x tiles.
//
// Named compile-time args: tpc, cb_gated, cb_sgather, cb_x, sem_s. Compile-time args: TensorAccessorArgs(x) from 0.
// Runtime args: 0 x addr, 1 first x tile, 2 is owner, 3 stream s, 4-5 owner NoC x, y.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t first_x = get_arg_val<uint32_t>(1);
    const bool is_owner = get_arg_val<uint32_t>(2) != 0;
    const uint32_t stream = get_arg_val<uint32_t>(3);
    const uint32_t owner_x = get_arg_val<uint32_t>(4);
    const uint32_t owner_y = get_arg_val<uint32_t>(5);

    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
    constexpr uint32_t cb_sgather = get_named_compile_time_arg_val("cb_sgather");
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t sem_s = get_named_compile_time_arg_val("sem_s");
    constexpr auto x_args = TensorAccessorArgs<0>();
    const auto x = TensorAccessor(x_args, x_addr);

    const uint32_t sgather_base = get_write_ptr(cb_sgather);
    if (is_owner) {
        const uint32_t x_bytes = get_tile_size(cb_x);
        cb_wait_front(cb_x, tpc);
        const uint32_t x_l1 = get_read_ptr(cb_x);
        for (uint32_t i = 0; i < tpc; ++i) {
            noc_async_write_page(first_x + i, x, x_l1 + i * x_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_x, tpc);
    } else {
        const uint32_t g_bytes = get_tile_size(cb_gated);
        cb_wait_front(cb_gated, tpc);
        noc_async_write(
            get_read_ptr(cb_gated),
            get_noc_addr(owner_x, owner_y, sgather_base + (stream - 1) * tpc * g_bytes),
            tpc * g_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(sem_s)), 1);
        cb_pop_front(cb_gated, tpc);
    }
    noc_async_atomic_barrier();
}
