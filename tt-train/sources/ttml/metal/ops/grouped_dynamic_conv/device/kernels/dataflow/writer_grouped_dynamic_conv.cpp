// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writes the grouped dynamic conv's output tiles for each work unit of this core.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt-train/sources/ttml/metal/common/dataflow_utils.hpp"

constexpr uint32_t cb_out = tt::CBIndex::c_16;

constexpr uint32_t mode = get_compile_time_arg_val(0);
constexpr uint32_t channel_tiles = get_compile_time_arg_val(2);
constexpr uint32_t group_tiles = get_compile_time_arg_val(3);
constexpr uint32_t kernel_size = get_compile_time_arg_val(4);
constexpr uint32_t row_splits = get_compile_time_arg_val(8);
constexpr auto out_args = TensorAccessorArgs<9>();

void kernel_main() {
    uint32_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t num_units = get_arg_val<uint32_t>(a++);
    const uint32_t start = get_arg_val<uint32_t>(a++);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);

    auto write_one = [&](uint32_t tile) {
        cb_wait_front(cb_out, 1U);
        noc_async_write_tile(tile, out, get_read_ptr(cb_out));
        noc_async_write_barrier();
        cb_pop_front(cb_out, 1U);
    };

    for (uint32_t u = start; u < start + num_units; ++u) {
        if constexpr (mode == 0U || mode == 1U) {
            write_one(u);  // unit u is tile (u / channel_tiles, u % channel_tiles) of a [rows, C] output
        } else if constexpr (mode == 2U) {
            const uint32_t r = u / group_tiles, gt = u % group_tiles;
            for (uint32_t o = 0; o < kernel_size; ++o) {
                write_one((r * kernel_size + o) * group_tiles + gt);
            }
        } else {
            // d base partials [row_splits, 1, K, C], see rows_per_split
            write_one(u % row_splits * channel_tiles + u / row_splits);
        }
    }
}
