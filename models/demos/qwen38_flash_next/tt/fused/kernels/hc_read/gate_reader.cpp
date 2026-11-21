// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), program B, reader. Worker k owns the flat residual tiles
// [k*tpc, (k+1)*tpc): it reads all of act (nlr bf16 tiles, from program A), the W_up tiles of its columns (nlr rows x
// tpc columns) and its xn tiles. The owner of a hidden column (the stream-0
// worker) also waits for the other streams' gated tiles, written straight into cb_sgather by their writers.
//
// Named compile-time args: tpc, nlr, streams, width_tiles, cb_act, cb_wup, cb_xn, cb_sgather, sem_s.
// Compile-time args: TensorAccessorArgs of act, W_up, xn, chained from 0.
// Runtime args: 0 act addr, 1 W_up addr, 2 xn addr, 3 first tile, 4 is owner.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "tools/profiler/kernel_profiler.hpp"

void kernel_main() {
    const uint32_t act_addr = get_arg_val<uint32_t>(0);
    const uint32_t wup_addr = get_arg_val<uint32_t>(1);
    const uint32_t xn_addr = get_arg_val<uint32_t>(2);
    const uint32_t first = get_arg_val<uint32_t>(3);
    const bool is_owner = get_arg_val<uint32_t>(4) != 0;

    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t nlr = get_named_compile_time_arg_val("nlr");
    constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
    constexpr uint32_t width_tiles = get_named_compile_time_arg_val("width_tiles");
    constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
    constexpr uint32_t cb_wup = get_named_compile_time_arg_val("cb_wup");
    constexpr uint32_t cb_xn = get_named_compile_time_arg_val("cb_xn");
    constexpr uint32_t cb_sgather = get_named_compile_time_arg_val("cb_sgather");
    constexpr uint32_t sem_s = get_named_compile_time_arg_val("sem_s");
    constexpr auto act_args = TensorAccessorArgs<0>();
    constexpr auto wup_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto xn_args = TensorAccessorArgs<wup_args.next_compile_time_args_offset()>();
    const auto act = TensorAccessor(act_args, act_addr);
    const auto wup = TensorAccessor(wup_args, wup_addr);
    const auto xn = TensorAccessor(xn_args, xn_addr);

    const uint32_t act_bytes = get_tile_size(cb_act);
    cb_reserve_back(cb_act, nlr);
    const uint32_t act_l1 = get_write_ptr(cb_act);
    for (uint32_t j = 0; j < nlr; ++j) {
        noc_async_read_page(j, act, act_l1 + j * act_bytes);
    }
    // W_up [nlr, width] tiles, row-major: row r, column first + i is page r * width_tiles + first + i.
    const uint32_t wup_bytes = get_tile_size(cb_wup);
    cb_reserve_back(cb_wup, nlr * tpc);
    const uint32_t wup_l1 = get_write_ptr(cb_wup);
    for (uint32_t r = 0; r < nlr; ++r) {
        for (uint32_t i = 0; i < tpc; ++i) {
            noc_async_read_page(r * width_tiles + first + i, wup, wup_l1 + (r * tpc + i) * wup_bytes);
        }
    }
    const uint32_t xn_bytes = get_tile_size(cb_xn);
    cb_reserve_back(cb_xn, tpc);
    const uint32_t xn_l1 = get_write_ptr(cb_xn);
    for (uint32_t i = 0; i < tpc; ++i) {
        noc_async_read_page(first + i, xn, xn_l1 + i * xn_bytes);
    }
    {
        DeviceZoneScopedN("B-read");
        noc_async_read_barrier();
    }
    cb_push_back(cb_act, nlr);
    cb_push_back(cb_wup, nlr * tpc);
    cb_push_back(cb_xn, tpc);

    if (is_owner) {
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_s));
        DeviceZoneScopedN("B-wait-streams");
        noc_semaphore_wait(landed, streams - 1);
        noc_semaphore_set(landed, 0);
        cb_reserve_back(cb_sgather, (streams - 1) * tpc);
        cb_push_back(cb_sgather, (streams - 1) * tpc);
    }
}
