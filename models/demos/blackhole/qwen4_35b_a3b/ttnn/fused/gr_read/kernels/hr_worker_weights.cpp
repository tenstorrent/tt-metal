// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_read (single program), worker c, NOC 1 kernel (the reader slot): streams the worker's weights from its DRAM bank,
// the down block (36 tiles) first and the up block (32 tiles) after it has landed, so the DRAM serves the down blocks
// of all workers first (the critical path) and the up blocks while the partial sums are exchanged.  One contiguous read
// each; the RISC blocks in the issue while the NoC is saturated, which is why the other RISC does everything else.
// Named compile-time args: cb_wd, cb_wu, down_tiles, up_tiles, up_delay_cycles.  Compile-time args:
// TensorAccessorArgs(weights). Runtime args: 0 weights addr, 1 c.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compile_time_args.h"
#include "hr_common.h"

void kernel_main() {
    const uint32_t weights_addr = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    constexpr uint32_t cb_wd = get_named_compile_time_arg_val("cb_wd");
    constexpr uint32_t cb_wu = get_named_compile_time_arg_val("cb_wu");
    constexpr uint32_t down_tiles = get_named_compile_time_arg_val("down_tiles");
    constexpr uint32_t up_tiles = get_named_compile_time_arg_val("up_tiles");
    constexpr uint32_t up_delay = get_named_compile_time_arg_val("up_delay_cycles");
    constexpr auto weights_args = TensorAccessorArgs<0>();

    const auto weights = TensorAccessor(weights_args, weights_addr);
    const Noc noc;
    DataflowBuffer wd(cb_wd);
    DataflowBuffer wu(cb_wu);
    const uint32_t w_bytes = get_tile_size(cb_wd);

    const uint32_t t_start = get_timestamp_32b();
    wd.reserve_back(down_tiles);
    wu.reserve_back(up_tiles);
    {
        DeviceZoneScopedN("ww_down");
        noc.async_read(
            weights, wd, down_tiles * w_bytes, {.page_id = c * (down_tiles + up_tiles)}, {.offset_bytes = 0});
        noc.async_read_barrier();
        wd.push_back(down_tiles);
    }
    {
        // The up block streams only after `up_delay` wall-clock cycles from kernel start (~ the time the DRAM needs for
        // the down blocks of all 64 workers): the up reads of workers whose down block arrived early would otherwise
        // take DRAM bandwidth from the workers still waiting for theirs, and the slowest of those sets the exchange
        // start.
        DeviceZoneScopedN("ww_delay");
        while (static_cast<uint32_t>(get_timestamp_32b() - t_start) < up_delay) {
        }
    }
    {
        DeviceZoneScopedN("ww_up");
        noc.async_read(
            weights,
            wu,
            up_tiles * w_bytes,
            {.page_id = c * (down_tiles + up_tiles) + down_tiles},
            {.offset_bytes = 0});
        noc.async_read_barrier();
        wu.push_back(up_tiles);
    }
}
