// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Dual-NOC reader (NCRISC) for ct2_act_mul: reads ONLY cb_a while BRISC reads cb_b + writes cb_out!
// Doubles aggregate L1 NOC read bandwidth for 1-tensor split and 2-tensor modes.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(0);
    constexpr uint32_t SPLIT_MODE = get_compile_time_arg_val(1);
    constexpr uint32_t WT_HALF    = get_compile_time_arg_val(2);
    constexpr auto a_args = TensorAccessorArgs<3>();

    const uint32_t a_addr     = get_arg_val<uint32_t>(0);
    const uint32_t start_tile = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles  = get_arg_val<uint32_t>(2);

    constexpr uint32_t cb_a = tt::CBIndex::c_0;
    const auto a_acc = TensorAccessor(a_args, a_addr, tile_bytes);

    if constexpr (SPLIT_MODE != 0) {
        constexpr uint32_t WT_FULL = 2u * WT_HALF;
        uint32_t row = start_tile / WT_HALF;
        uint32_t col = start_tile - row * WT_HALF;
        uint32_t row_base = row * WT_FULL;
        uint32_t rem = num_tiles;
        while (rem > 0) {
            const uint32_t blk = (rem >= 4u) ? 4u : rem;
            cb_reserve_back(cb_a, blk);
            const uint32_t a_l1 = get_write_ptr(cb_a);
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_read_page(row_base + col, a_acc, a_l1 + i * tile_bytes);
                ++col;
                if (col == WT_HALF) {
                    col = 0;
                    row_base += WT_FULL;
                }
            }
            noc_async_read_barrier();
            cb_push_back(cb_a, blk);
            rem -= blk;
        }
    } else {
        const uint32_t end_tile = start_tile + num_tiles;
        for (uint32_t t = start_tile; t < end_tile; ) {
            const uint32_t blk = (end_tile - t >= 4u) ? 4u : (end_tile - t);
            cb_reserve_back(cb_a, blk);
            const uint32_t a_l1 = get_write_ptr(cb_a);
            for (uint32_t i = 0; i < blk; ++i) {
                noc_async_read_page(t + i, a_acc, a_l1 + i * tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_a, blk);
            t += blk;
        }
    }
}
