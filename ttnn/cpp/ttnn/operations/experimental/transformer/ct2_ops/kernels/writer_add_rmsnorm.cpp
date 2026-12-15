// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Dual-NOC reader/writer for ct2_add_rmsnorm:
// - BRISC reads cb_res on the opposite NOC in parallel with NCRISC reading cb_x (2x read BW!).
// - Streams in-place x_out directly from cb_sum (WT tiles) without duplicate pack.
// - Double-buffered cb_h_out (2 * WT tiles): ZERO per-block NOC write flushes and ZERO cross-row flushes!

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t WT             = get_compile_time_arg_val(0);
    constexpr uint32_t H_TILE_BYTES   = get_compile_time_arg_val(1);
    constexpr uint32_t RES_TILE_BYTES = get_compile_time_arg_val(2);
    constexpr uint32_t BLK            = 4u;

    constexpr auto x_args   = TensorAccessorArgs<3>();
    constexpr auto h_args   = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto res_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const uint32_t x_addr    = get_arg_val<uint32_t>(0);
    const uint32_t h_addr    = get_arg_val<uint32_t>(1);
    const uint32_t res_addr  = get_arg_val<uint32_t>(2);
    const uint32_t start_row = get_arg_val<uint32_t>(3);
    const uint32_t num_rows  = get_arg_val<uint32_t>(4);

    constexpr uint32_t cb_res   = tt::CBIndex::c_1;
    constexpr uint32_t cb_x_ack = tt::CBIndex::c_16;
    constexpr uint32_t cb_h_out = tt::CBIndex::c_17;
    constexpr uint32_t cb_sum   = tt::CBIndex::c_24;
    constexpr uint32_t tile_bytes = 2048u;

    const auto x_acc   = TensorAccessor(x_args,   x_addr,   tile_bytes);
    const auto h_acc   = TensorAccessor(h_args,   h_addr,   H_TILE_BYTES);
    const auto res_acc = TensorAccessor(res_args, res_addr, RES_TILE_BYTES);

    const uint32_t sum_base = get_read_ptr(cb_sum);

    for (uint32_t r = 0; r < num_rows; ++r) {
        const uint32_t base_tile = (start_row + r) * WT;

        // Read cb_res on opposite NOC (4-tile wakeup, then 8-tile bursts)
        uint32_t rc = 0;
        while (rc < WT) {
            const uint32_t step = (rc == 0u) ? 4u : 8u;
            const uint32_t blk = (rc + step <= WT) ? step : (WT - rc);
            cb_reserve_back(cb_res, blk);
            uint32_t rl = get_write_ptr(cb_res);
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_read_page(base_tile + rc + i, res_acc, rl + i * RES_TILE_BYTES);
            }
            noc_async_read_barrier();
            cb_push_back(cb_res, blk);
            rc += blk;
        }

        // Phase 1: stream updated x in-place directly from cb_sum (TRISC pops cb_sum after cb_x_ack!)
        for (uint32_t c = 0; c < WT; c += BLK) {
            const uint32_t blk = (c + BLK <= WT) ? BLK : (WT - c);
            cb_wait_front(cb_sum, c + blk);
            const uint32_t xl = sum_base + c * tile_bytes;
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_write_page(base_tile + c + i, x_acc, xl + i * tile_bytes);
            }
        }
        noc_async_writes_flushed();
        if (r > 0u) {
            cb_pop_front(cb_h_out, WT);
        }
        cb_reserve_back(cb_x_ack, 1);
        cb_push_back(cb_x_ack, 1);

        // Phase 2: write normalized h_out from double-buffered cb_h_out (slot r & 1) with ZERO flushes!
        const uint32_t hl_base = get_read_ptr(cb_h_out);
        for (uint32_t c = 0; c < WT; c += BLK) {
            const uint32_t blk = (c + BLK <= WT) ? BLK : (WT - c);
            cb_wait_front(cb_h_out, c + blk);
            const uint32_t hl = hl_base + c * H_TILE_BYTES;
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_write_page(base_tile + c + i, h_acc, hl + i * H_TILE_BYTES);
            }
        }
    }

    if (num_rows > 0u) {
        noc_async_write_barrier();
        cb_pop_front(cb_h_out, WT);
    }
}
