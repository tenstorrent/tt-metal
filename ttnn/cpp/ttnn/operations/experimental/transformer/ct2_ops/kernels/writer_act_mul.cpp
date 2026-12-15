// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Dual-NOC companion reader + pipelined writer (BRISC) for ct2_act_mul:
// - Reads cb_b on BRISC's NOC concurrently with NCRISC reading cb_a on the opposite NOC!
// - Overlaps draining cb_out with in-flight cb_b reads (full-duplex NOC utilization).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t out_tile_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t in_tile_bytes  = get_compile_time_arg_val(1);
    constexpr uint32_t SPLIT_MODE     = get_compile_time_arg_val(2);
    constexpr uint32_t WT_HALF        = get_compile_time_arg_val(3);
    constexpr auto out_args = TensorAccessorArgs<4>();
    constexpr auto b_args   = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t out_addr   = get_arg_val<uint32_t>(0);
    const uint32_t b_addr     = get_arg_val<uint32_t>(1);
    const uint32_t start_tile = get_arg_val<uint32_t>(2);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(3);

    constexpr uint32_t cb_b   = tt::CBIndex::c_1;
    constexpr uint32_t cb_out = tt::CBIndex::c_16;

    const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);
    const auto b_acc   = TensorAccessor(b_args,   b_addr,   in_tile_bytes);

    constexpr uint32_t WT_FULL = 2u * WT_HALF;
    uint32_t row = (SPLIT_MODE != 0) ? (start_tile / WT_HALF) : 0u;
    uint32_t col = (SPLIT_MODE != 0) ? (start_tile - row * WT_HALF) : 0u;
    uint32_t row_base = row * WT_FULL;

    uint32_t rd_done = 0u;
    uint32_t wr_done = 0u;

    auto drain_one_out = [&]() {
        const uint32_t wrem = num_tiles - wr_done;
        const uint32_t wblk = (wrem >= 4u) ? 4u : wrem;
        cb_wait_front(cb_out, wblk);
        const uint32_t out_l1 = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < wblk; ++i) {
            noc_async_write_page(start_tile + wr_done + i, out_acc, out_l1 + i * out_tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, wblk);
        wr_done += wblk;
    };

    auto try_drain_out = [&]() {
        while (wr_done < num_tiles) {
            const uint32_t wrem = num_tiles - wr_done;
            const uint32_t wblk = (wrem >= 4u) ? 4u : wrem;
            if (!cb_pages_available_at_front(cb_out, wblk)) {
                break;
            }
            const uint32_t out_l1 = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < wblk; ++i) {
                noc_async_write_page(start_tile + wr_done + i, out_acc, out_l1 + i * out_tile_bytes);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, wblk);
            wr_done += wblk;
        }
    };

    while (rd_done < num_tiles) {
        // Keep at most 8 tiles of b ahead of drained outputs so cb_b (16t) and cb_out (16t) never deadlock!
        if ((rd_done - wr_done) >= 8u) {
            drain_one_out();
        }
        const uint32_t rrem = num_tiles - rd_done;
        const uint32_t rblk = (rrem >= 4u) ? 4u : rrem;
        cb_reserve_back(cb_b, rblk);
        const uint32_t b_l1 = get_write_ptr(cb_b);
        if constexpr (SPLIT_MODE != 0) {
            for (uint32_t i = 0; i < rblk; ++i) {
                noc_async_read_page(row_base + col + WT_HALF, b_acc, b_l1 + i * in_tile_bytes);
                ++col;
                if (col == WT_HALF) {
                    col = 0;
                    row_base += WT_FULL;
                }
            }
        } else {
            for (uint32_t i = 0; i < rblk; ++i) {
                noc_async_read_page(start_tile + rd_done + i, b_acc, b_l1 + i * in_tile_bytes);
            }
        }
        // Overlap draining ready output tiles while cb_b NOC reads are in flight!
        try_drain_out();
        noc_async_read_barrier();
        cb_push_back(cb_b, rblk);
        rd_done += rblk;
    }

    while (wr_done < num_tiles) {
        drain_one_out();
    }
    noc_async_write_barrier();
}
