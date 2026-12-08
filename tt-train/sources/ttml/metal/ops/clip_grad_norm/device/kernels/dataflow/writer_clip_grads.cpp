// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "grad_segments.hpp"

constexpr uint32_t cb_norm = tt::CBIndex::c_4;
constexpr uint32_t cb_coef = tt::CBIndex::c_5;
constexpr uint32_t cb_out = tt::CBIndex::c_6;

constexpr auto norm_args = TensorAccessorArgs<0>();
constexpr auto grad_args = TensorAccessorArgs<norm_args.next_compile_time_args_offset()>();

// Core 0 writes the norm. Unless the clip coefficient is exactly 1, every core writes its scaled tiles back over the
// gradients they came from, one write flush per block.
void kernel_main() {
    uint32_t arg = 0;
    const bool writes_norm = get_arg_val<uint32_t>(arg++) != 0U;
    const uint32_t norm_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t num_tiles = get_arg_val<uint32_t>(arg++);

    if (writes_norm) {
        const uint32_t norm_bytes = get_tile_size(cb_norm);
        write_tiles_by_row(
            cb_norm, TensorAccessor(norm_args, norm_addr, norm_bytes), /* start */ 0, onetile, norm_bytes, onetile);
    }
    if (coefficient_is_one(cb_coef)) {
        return;
    }

    const uint32_t tile_bytes = get_tile_size(cb_out);
    uint32_t tiles_left = num_tiles;
    uint32_t block = 0U;
    uint32_t block_slot = 0U;
    uint32_t block_addr = 0U;
    for_each_segment_tile(arg, grad_args, tile_bytes, [&](const auto& grad, uint32_t tile, const TilePosition&) {
        if (block_slot == 0U) {
            block = std::min(clip_layout::kBlockTiles, tiles_left);
            cb_wait_front(cb_out, block);
            block_addr = get_read_ptr(cb_out);
        }
        noc_async_write_page(tile, grad, block_addr + block_slot * tile_bytes);
        --tiles_left;
        if (++block_slot == block) {
            noc_async_writes_flushed();
            cb_pop_front(cb_out, block);
            block_slot = 0U;
        }
    });
    noc_async_write_barrier();
}
