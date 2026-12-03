// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// rms_norm_ttnn's own ROW_MAJOR stick staging (CHANGELOG MN.1): the TILE-granularity read_sticks_for_tilize and
// write_sticks_after_untilize the reader / writer call, copied from the llk_helper_library branch's
// kernel_lib/tilize_helpers_dataflow.inl (main's kernel_lib has no such file); the same NoC calls in the same order.
//
//   read_sticks_for_tilize<cb>(acc, rows, row_bytes, start_page, byte_offset): per block of up to tile_h rows,
//     reserve ceil(row_bytes / tile row bytes) pages of cb, read each row's row_bytes from page start_page + row at
//     byte_offset to its row slot (pitch = row_bytes rounded up to a tile row), one barrier, push.
//   write_sticks_after_untilize<cb>(...): the mirror (wait, write each row, one barrier, pop).

#pragma once

#include <cstdint>

#include "api/alignment.h"
#include "api/dataflow/dataflow_api.h"

namespace rms_norm_sticks {

namespace detail {
constexpr uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
}  // namespace detail

template <uint32_t cb_id, typename Accessor>
FORCE_INLINE void read_sticks_for_tilize(
    const Accessor& accessor,
    uint32_t total_num_rows,
    uint32_t row_bytes,
    uint32_t start_page = 0,
    uint32_t byte_offset_within_page = 0) {
    constexpr uint32_t tile_h = unpack_tile_r_dim[cb_id];
    constexpr uint32_t tile_w = unpack_tile_c_dim[cb_id];
    constexpr uint32_t tile_size = get_tile_size(cb_id);
    constexpr uint32_t tile_hw = get_tile_hw(cb_id);
    constexpr uint32_t elem_size = tile_size / tile_hw;
    constexpr uint32_t tile_row_bytes = tile_w * elem_size;
    ASSERT(tile_size % tile_hw == 0);  // not a block-float format
    ASSERT(total_num_rows > 0);
    ASSERT(row_bytes > 0);

    const uint32_t padded_row_bytes = align(row_bytes, tile_row_bytes);
    const uint32_t width_in_tiles = padded_row_bytes / tile_row_bytes;
    const uint32_t total_blocks = detail::div_up(total_num_rows, tile_h);
    // compute waits for width_in_tiles pages per block: a smaller CB would deadlock
    const uint32_t cb_capacity = get_local_cb_interface(cb_id).fifo_num_pages;
    if (cb_capacity > 0) {
        ASSERT(width_in_tiles <= cb_capacity);
    }

    for (uint32_t block = 0; block < total_blocks; block++) {
        const uint32_t block_row = block * tile_h;
        uint32_t rows_this_block = total_num_rows - block_row;
        if (rows_this_block > tile_h) {
            rows_this_block = tile_h;
        }
        cb_reserve_back(cb_id, width_in_tiles);
        uint32_t l1_addr = get_write_ptr(cb_id);
        for (uint32_t row = 0; row < rows_this_block; row++) {
            const uint64_t noc_addr = accessor.get_noc_addr(start_page + block_row + row, byte_offset_within_page);
            noc_async_read(noc_addr, l1_addr, row_bytes);
            l1_addr += padded_row_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(cb_id, width_in_tiles);
    }
}

template <uint32_t cb_id, typename Accessor>
FORCE_INLINE void write_sticks_after_untilize(
    const Accessor& accessor,
    uint32_t total_num_rows,
    uint32_t row_bytes,
    uint32_t start_page = 0,
    uint32_t byte_offset_within_page = 0) {
    constexpr uint32_t tile_h = unpack_tile_r_dim[cb_id];
    constexpr uint32_t tile_w = unpack_tile_c_dim[cb_id];
    constexpr uint32_t tile_size = get_tile_size(cb_id);
    constexpr uint32_t tile_hw = get_tile_hw(cb_id);
    constexpr uint32_t elem_size = tile_size / tile_hw;
    constexpr uint32_t tile_row_bytes = tile_w * elem_size;
    ASSERT(tile_size % tile_hw == 0);
    ASSERT(total_num_rows > 0);
    ASSERT(row_bytes > 0);

    const uint32_t padded_row_bytes = align(row_bytes, tile_row_bytes);
    const uint32_t width_in_tiles = padded_row_bytes / tile_row_bytes;
    const uint32_t total_blocks = detail::div_up(total_num_rows, tile_h);
    const uint32_t cb_capacity = get_local_cb_interface(cb_id).fifo_num_pages;
    if (cb_capacity > 0) {
        ASSERT(width_in_tiles <= cb_capacity);
    }

    for (uint32_t block = 0; block < total_blocks; block++) {
        const uint32_t block_row = block * tile_h;
        uint32_t rows_this_block = total_num_rows - block_row;
        if (rows_this_block > tile_h) {
            rows_this_block = tile_h;
        }
        cb_wait_front(cb_id, width_in_tiles);
        uint32_t l1_addr = get_read_ptr(cb_id);
        for (uint32_t row = 0; row < rows_this_block; row++) {
            const uint64_t noc_addr = accessor.get_noc_addr(start_page + block_row + row, byte_offset_within_page);
            noc_async_write(l1_addr, noc_addr, row_bytes);
            l1_addr += padded_row_bytes;
        }
        noc_async_write_barrier();
        cb_pop_front(cb_id, width_in_tiles);
    }
}

}  // namespace rms_norm_sticks
