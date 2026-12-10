// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gen_to_memory_config general path (Refinement 7): every placement both sides' TensorAccessors can address
// (interleaved, legacy 2D sharded in either orientation, ND sharded), any rank, ROW_MAJOR or TILE, any dtype.
//
// Work is a flat range of items, item = (logical row r, output page k of that row, piece p of that page):
//   TILE       row = one tile row of the logical tile grid, a page = one tile on both sides (page units = 1);
//   ROW_MAJOR  row = one logical element row, a page = page_units elements (the row, or one shard's width of it);
//              a page larger than the L1 slot budget moves in pieces of piece_units elements (64 B multiples).
// A row's page id on each side is its row index in that side's padded row grid times that side's pages per row,
// plus the page column, so differing padded shapes (sharded ROW_MAJOR pads W to the shard width; ND shards may pad
// outer dims) map through the logical row coordinates.
//
// Compile-time args (shared by the reader, the writer and the host, gen_to_memory_config_program_descriptor.py):
//   0 in_page_units   1 out_page_units   2 w_units   3 items_per_row   4 in_pages_per_row   5 out_pages_per_row
//   6 unit_bytes      7 in_page_bytes    8 out_page_bytes   9 block_pages
//   10 cb_read (reader fills)   11 cb_write (writer drains)   12 cb_scratch (segment staging)   13 align
//   14 row_rank   15 in_rows_identity   16 out_rows_identity   17 piece_units   18 pieces_per_page
//   19 write_block_pages (pages per writer flush / CB handshake; block_pages is the reader's)
//   20..27 logical row dims, 28..35 input padded row dims, 36..43 output padded row dims (outermost first,
//          leading entries 1)
//   44.. source TensorAccessorArgs, then target TensorAccessorArgs
// Runtime args: 0 first item, 1 item count, 2 run length, 3 run stride. A core walks its items in runs of run length
// consecutive items, run k starting at first + k x run stride: one run = a contiguous range; runs of 1 strided by the
// L1 bank count = the pages of this core's own bank; runs of a shard's width strided by the tensor's tile columns =
// this core's own shard (Refinement 8). Common runtime args: 0 source base, 1 target base.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace g6g {

constexpr uint32_t in_page_units = get_compile_time_arg_val(0);
constexpr uint32_t out_page_units = get_compile_time_arg_val(1);
constexpr uint32_t w_units = get_compile_time_arg_val(2);
constexpr uint32_t items_per_row = get_compile_time_arg_val(3);
constexpr uint32_t in_pages_per_row = get_compile_time_arg_val(4);
constexpr uint32_t out_pages_per_row = get_compile_time_arg_val(5);
constexpr uint32_t unit_bytes = get_compile_time_arg_val(6);
constexpr uint32_t in_page_bytes = get_compile_time_arg_val(7);
constexpr uint32_t out_page_bytes = get_compile_time_arg_val(8);
constexpr uint32_t block_pages = get_compile_time_arg_val(9);
constexpr uint32_t cb_read = get_compile_time_arg_val(10);
constexpr uint32_t cb_write = get_compile_time_arg_val(11);
constexpr uint32_t cb_scratch = get_compile_time_arg_val(12);
constexpr uint32_t align = get_compile_time_arg_val(13);
constexpr uint32_t row_rank = get_compile_time_arg_val(14);
constexpr bool in_rows_identity = get_compile_time_arg_val(15) != 0;
constexpr bool out_rows_identity = get_compile_time_arg_val(16) != 0;
constexpr uint32_t piece_units = get_compile_time_arg_val(17);
constexpr uint32_t pieces_per_page = get_compile_time_arg_val(18);
constexpr uint32_t write_block_pages = get_compile_time_arg_val(19);

constexpr uint32_t MAX_ROW_RANK = 8;
constexpr uint32_t LOGICAL_DIMS = 20;
constexpr uint32_t IN_DIMS = LOGICAL_DIMS + MAX_ROW_RANK;
constexpr uint32_t OUT_DIMS = IN_DIMS + MAX_ROW_RANK;

// An output page (piece) gathered from more than one input page, or from an offset inside one: page widths differ,
// or pages move in pieces.
constexpr bool segmented = in_page_units != out_page_units || pieces_per_page > 1;

constexpr auto src_args = TensorAccessorArgs<OUT_DIMS + MAX_ROW_RANK>();
constexpr auto dst_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();

// Logical row r -> row index in the padded row grid whose dims start at CT arg PADDED.
template <uint32_t PADDED>
FORCE_INLINE uint32_t map_row(uint32_t r) {
    uint32_t padded_row = 0;
    uint32_t stride = 1;
    for (uint32_t i = 0; i < row_rank; ++i) {
        const uint32_t d = MAX_ROW_RANK - 1 - i;
        const uint32_t logical_dim = kernel_compile_time_args[LOGICAL_DIMS + d];
        const uint32_t coord = r % logical_dim;
        r /= logical_dim;
        padded_row += coord * stride;
        stride *= kernel_compile_time_args[PADDED + d];
    }
    return padded_row;
}

FORCE_INLINE uint32_t in_row_of(uint32_t r) {
    if constexpr (in_rows_identity) {
        return r;
    } else {
        return map_row<IN_DIMS>(r);
    }
}

FORCE_INLINE uint32_t out_row_of(uint32_t r) {
    if constexpr (out_rows_identity) {
        return r;
    } else {
        return map_row<OUT_DIMS>(r);
    }
}

// Item i -> (row, output page column, piece of that page); the caller steps it along its runs by step().
// items_per_row = output pages per logical row x pieces_per_page.
struct ItemCursor {
    uint32_t item;
    uint32_t row;
    uint32_t col;
    uint32_t piece;
    explicit ItemCursor(uint32_t first) :
        item(first),
        row(first / items_per_row),
        col(first % items_per_row / pieces_per_page),
        piece(first % items_per_row % pieces_per_page) {}
    FORCE_INLINE void next() {
        ++item;
        if (++piece == pieces_per_page) {
            piece = 0;
            if (++col * pieces_per_page == items_per_row) {
                col = 0;
                ++row;
            }
        }
    }
    // First element column of this item's piece, and its end (clipped to the output page).
    FORCE_INLINE uint32_t begin() const { return col * out_page_units + piece * piece_units; }
    FORCE_INLINE uint32_t end() const {
        const uint32_t piece_end = begin() + piece_units;
        const uint32_t page_end = (col + 1) * out_page_units;
        return piece_end < page_end ? piece_end : page_end;
    }
};

// A core's walk over its items: runs of run_len consecutive items, run k starting at first + k x run_stride.
struct RunCursor : ItemCursor {
    uint32_t run_start;
    uint32_t run_len;
    uint32_t run_stride;
    uint32_t in_run = 0;
    RunCursor(uint32_t first, uint32_t len, uint32_t stride) :
        ItemCursor(first), run_start(first), run_len(len), run_stride(stride) {}
    FORCE_INLINE void step() {
        if (++in_run < run_len) {
            next();
        } else {
            in_run = 0;
            run_start += run_stride;
            static_cast<ItemCursor&>(*this) = ItemCursor(run_start);
        }
    }
};

}  // namespace g6g
