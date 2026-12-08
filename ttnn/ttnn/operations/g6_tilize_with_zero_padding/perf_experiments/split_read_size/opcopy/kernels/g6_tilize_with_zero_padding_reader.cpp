// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding reader (NCRISC / NoC0) — block ops `load_rows_block` + `zero_pad_rows_block`.
//
// Unit u = (row_block, col_block): row_block = u / num_col_blocks, col_block = u % num_col_blocks.
// A unit covers up to block_tile_rows tile rows x block_width_tiles tile columns, and is split into
// pieces (the pipeline grain, Refinement 1): piece (t, p) = tile row t x tile columns
// [p*piece_tiles, (p+1)*piece_tiles), p < sub_blocks. Pieces are laid out piece-major in the unit's
// reservation, each in the tilize helper's input layout (32 rows of piece_chunk bytes).
// Per unit:
//   reserve the whole unit; zero the padding rows of every piece in an image's last tile row
//   (async_write_zeros, NoC loopback, never reads past input row H-1);
//   issue each piece's live-row reads tagged with its own transaction id (ring of read_trids);
//   retire pieces in order with a per-trid barrier and push each one as soon as it lands, so compute
//   tilizes piece i while the reads of pieces > i are still in flight. The zero barrier precedes the
//   unit's first push. sub_blocks = 1 is the one-push-per-unit schedule.
//   stagger != 0 (bank stagger, lamp L4): a piece's rows are issued starting at row u mod 32 (0 if past the live rows)
//   and wrapping, so the grid's cores do not all open on the same DRAM bank (rows start at 32*k).
//
// Helper deviation (design "Helpers considered and rejected"): dataflow_kernel_lib::read_sticks_for_tilize
// pushes each slot with stale padding rows and has no hook between reserve and push for the zero fill.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_rows_in = get_compile_time_arg_val(0);
    constexpr uint32_t block_width_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(2);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_tile_rows = get_compile_time_arg_val(4);
    constexpr uint32_t tile_rows_per_image = get_compile_time_arg_val(5);
    constexpr uint32_t height = get_compile_time_arg_val(6);
    constexpr uint32_t chunk_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t sub_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t read_trids = get_compile_time_arg_val(9);
    constexpr uint32_t stagger = get_compile_time_arg_val(10);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(11);       // live bytes of one input row (W * elem)
    constexpr uint32_t rows_per_image = get_compile_time_arg_val(12);  // input page-row stride per image
    constexpr uint32_t row_pages = get_compile_time_arg_val(13);       // input pages per row (>1: width-sharded)
    constexpr uint32_t page_bytes = get_compile_time_arg_val(14);
    constexpr auto input_args = TensorAccessorArgs<15>();

    constexpr uint32_t tile_height = 32;
    constexpr uint32_t piece_tiles = block_width_tiles / sub_blocks;
    constexpr uint32_t piece_chunk = chunk_bytes / sub_blocks;   // one row's share of a piece
    constexpr uint32_t piece_bytes = tile_height * piece_chunk;  // piece_tiles tiles
    static_assert(piece_tiles * sub_blocks == block_width_tiles, "sub_blocks must divide block_width_tiles");
    static_assert(read_trids >= 1 && read_trids <= 15, "transaction ids 1..15");

    const uint32_t src_addr = get_arg_val<uint32_t>(0);
    const uint32_t unit_start = get_arg_val<uint32_t>(1);
    const uint32_t num_units = get_arg_val<uint32_t>(2);

    const auto input = TensorAccessor(input_args, src_addr);
    Noc noc;

    // Read `len` live bytes of input row `row` starting at byte `col` into L1 `dst`. One page per row
    // (interleaved / height-sharded) is a single read; a row split over pages (width / block sharded)
    // is read page segment by page segment.
    auto read_row = [&](uint32_t row, uint32_t col, uint32_t dst, uint32_t len) {
        if constexpr (row_pages == 1) {
            noc_async_read(input.get_noc_addr(row, col), dst, len);
        } else {
            while (len > 0) {
                const uint32_t pg = col / page_bytes;
                const uint32_t off = col - pg * page_bytes;
                const uint32_t n = (page_bytes - off) < len ? (page_bytes - off) : len;
                noc_async_read(input.get_noc_addr(row * row_pages + pg, off), dst, n);
                col += n;
                dst += n;
                len -= n;
            }
        }
    };
    CircularBuffer cb(cb_rows_in);

    for (uint32_t u = unit_start; u < unit_start + num_units; ++u) {
        const uint32_t row_block = u / num_col_blocks;
        const uint32_t col_block = u - row_block * num_col_blocks;
        const uint32_t first_tile_row = row_block * block_tile_rows;
        const uint32_t rows_left = tensor_tile_rows - first_tile_row;
        const uint32_t tile_rows = rows_left < block_tile_rows ? rows_left : block_tile_rows;
        const uint32_t col_offset = col_block * chunk_bytes;
        const uint32_t num_pieces = tile_rows * sub_blocks;

        {
            MaybeDeviceZoneScope("reader_reserve");
            cb.reserve_back(num_pieces * piece_tiles);
        }
        const uint32_t slot = cb.get_write_ptr();

        // Live bytes of each row inside this column block: < chunk_bytes only in the block holding the
        // W tail (W not a multiple of 32). That unit is zeroed whole (and the zeros retired) before its
        // reads land on top, so the padding columns are +0 and no read races a zero write.
        const uint32_t block_live = (row_bytes - col_offset) < chunk_bytes ? (row_bytes - col_offset) : chunk_bytes;
        const bool w_tail = block_live < chunk_bytes;
        bool zeroed = false;
        {
            MaybeDeviceZoneScope("reader_zero_issue");
            if (w_tail) {
                noc.async_write_zeros(cb, num_pieces * piece_bytes, {.offset_bytes = 0});
                noc.write_zeros_l1_barrier();
            }
            for (uint32_t t = 0; t < tile_rows && !w_tail; ++t) {
                const uint32_t tile_row = first_tile_row + t;
                const uint32_t image = tile_row / tile_rows_per_image;
                const uint32_t h0 = (tile_row - image * tile_rows_per_image) * tile_height;
                const uint32_t live = (height - h0) < tile_height ? (height - h0) : tile_height;
                if (live < tile_height) {
                    for (uint32_t p = 0; p < sub_blocks; ++p) {
                        noc.async_write_zeros(
                            cb,
                            (tile_height - live) * piece_chunk,
                            {.offset_bytes = (t * sub_blocks + p) * piece_bytes + live * piece_chunk});
                    }
                    zeroed = true;
                }
            }
        }

        uint32_t pushed = 0;
        auto retire_oldest = [&]() {
            dataflow_kernel_lib::async_read_barrier_with_trid(noc, (pushed % read_trids) + 1);
            if (pushed == 0 && zeroed) {
                noc.write_zeros_l1_barrier();
            }
            cb.push_back(piece_tiles);
            ++pushed;
        };

        {
            // Read issue; with more pieces than trids it also holds the in-loop retires (barrier + push).
            MaybeDeviceZoneScope("reader_read_issue");
            for (uint32_t i = 0; i < num_pieces; ++i) {
                if (i >= read_trids) {
                    retire_oldest();  // frees trid (i % read_trids) + 1 for this piece
                }
                const uint32_t t = i / sub_blocks;
                const uint32_t p = i - t * sub_blocks;
                const uint32_t tile_row = first_tile_row + t;
                const uint32_t image = tile_row / tile_rows_per_image;
                const uint32_t h0 = (tile_row - image * tile_rows_per_image) * tile_height;
                const uint32_t live = (height - h0) < tile_height ? (height - h0) : tile_height;
                const uint32_t page0 = image * rows_per_image + h0;
                const uint32_t src_offset = col_offset + p * piece_chunk;
                const uint32_t dst0 = slot + i * piece_bytes;
                // Live bytes of this piece's rows (W tail: may be short, or 0 for a piece wholly in the padding).
                const uint32_t p_lo = p * piece_chunk;
                const uint32_t piece_live =
                    block_live <= p_lo ? 0 : ((block_live - p_lo) < piece_chunk ? (block_live - p_lo) : piece_chunk);
                dataflow_kernel_lib::set_read_trid(noc, (i % read_trids) + 1);
                // u mod 32 (mask, no software divide); a short tail row restarts at 0 past its live rows.
                uint32_t r0 = stagger ? (u & (tile_height - 1)) : 0;
                r0 = r0 < live ? r0 : 0;
                // Two straight runs [r0, live) then [0, r0): no per-read wrap test.
                if (piece_live == 0) {
                    continue;
                }
                for (uint32_t r = r0; r < live; ++r) {
                    read_row(page0 + r, src_offset, dst0 + r * piece_chunk, piece_live);
                }
                for (uint32_t r = 0; r < r0; ++r) {
                    read_row(page0 + r, src_offset, dst0 + r * piece_chunk, piece_live);
                }
            }
        }
        MaybeDeviceZoneScope("reader_retire");  // read barrier (+ zero barrier) + push: the read latency
        while (pushed < num_pieces) {
            retire_oldest();
        }
    }
    dataflow_kernel_lib::set_read_trid(noc, 0);
}
