// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for per_token_cast_to_fp8. Outputs are ROW_MAJOR for both input layouts. Mirror of the reader:
// the compute produces, per block, tile_h output_e4m3 block-rows plus one fp32 scale tile whose column 0
// holds the tile_h per-block scales (pulled out by extract_first_column).
//
// ROW_MAJOR input: the writer walks the same flat block stream as the reader with a (current_row,
// current_col) cursor and: writes each bank-contiguous run of output_e4m3 blocks back to its row at the
// current block column offset (one NoC async write per run, mirroring the reader's contiguous reads);
// accumulates per-block scales into a persistent per-token scale-row scratch and flushes the full row
// (page-aligned source -> aligned DRAM page) when the token's last block is emitted. A block may straddle
// tokens and a token may straddle blocks, so the scratch and cursor persist across blocks.
//
// INPUT_TILE_LAYOUT: each block maps to (row-tile, column-block); e4m3 rows go to their folded RM output
// rows (padding rows skipped) and each row-tile's scales are staged and flushed as one contiguous run per row.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"

// Extract column 0 of one fp32 tile into out[0..tile_h) (one value per block row); face-aware walk.
template <uint32_t face_h, uint32_t face_w, uint32_t FACE_ROWS, uint32_t FACE_ROW_STRIDE>
static inline void extract_first_column(volatile tt_l1_ptr uint32_t* tile, uint32_t* out) {
    uint32_t s = 0;
    uint32_t face_base = 0;  // = face_row * FACE_ROW_STRIDE
    for (uint32_t fr = 0; fr < FACE_ROWS; ++fr) {
        uint32_t col0_idx = face_base;  // in-face row 0, col 0
        for (uint32_t r = 0; r < face_h; ++r) {
            out[s] = tile[col0_idx];
            col0_idx += face_w;
            ++s;
        }
        face_base += FACE_ROW_STRIDE;
    }
}

void kernel_main() {
#ifdef INPUT_TILE_LAYOUT
    uint32_t block_offset = get_arg(args::block_offset);                // first global block of this core
    uint32_t num_blocks = get_arg(args::num_blocks);                    // blocks owned by this core
    uint32_t rows_per_batch = get_arg(args::rows_per_batch);            // R = logical rows per batch (dim -2)
    uint32_t row_tiles_per_batch = get_arg(args::row_tiles_per_batch);  // ceil(R / tile_h)
#else
    uint32_t num_blocks = get_arg(args::num_blocks);
    uint32_t start_row = get_arg(args::start_row);  // absolute first row of this core's stream
    uint32_t num_rows = get_arg(args::num_rows);    // rows owned by this core
    uint32_t width = get_arg(args::width);          // H (elements per row)
#endif

    constexpr uint32_t output_e4m3_block_bytes = get_arg(args::output_e4m3_block_bytes);    // 128 (1 byte/elem)
    constexpr uint32_t scale_blocks_per_row = get_arg(args::scale_blocks_per_row);          // H / 128 (full row width)
    constexpr uint32_t scale_aligned_page_bytes = get_arg(args::scale_aligned_page_bytes);  // per-row scratch footprint
    constexpr uint32_t tile_h = get_arg(args::tile_h);
    constexpr uint32_t tile_w = get_arg(args::tile_w);
    constexpr uint32_t face_h = get_arg(args::face_h);
    constexpr uint32_t face_w = get_arg(args::face_w);
    constexpr uint32_t block_w = 128;
    constexpr uint32_t tiles_per_block = block_w / tile_w;
    constexpr uint32_t scale_bytes = sizeof(uint32_t);                // fp32 scale = one 32-bit word = 4 bytes
    constexpr uint32_t face_elems = face_h * face_w;                  // fp32 per face
    constexpr uint32_t faces_per_row = tile_w / face_w;               // face columns per tile
    constexpr uint32_t FACE_ROWS = tile_h / face_h;                   // face rows per tile
    constexpr uint32_t FACE_ROW_STRIDE = faces_per_row * face_elems;  // fp32 stride per face row

    const auto output_e4m3 = TensorAccessor(tensor::output_e4m3);
    const auto scale = TensorAccessor(tensor::output_scale);
    Noc noc;
    DataflowBuffer dfb_output_e4m3(dfb::output_e4m3);
    DataflowBuffer dfb_scale_tiles(dfb::scale_tiles);
    Scratchpad<volatile uint32_t> scale_scratch(scratch::scale_scratch);

    // Persistent scale scratch (writer-private), reused across blocks / row-tiles. On Quasar DM the stores go
    // through the data cache; releasing each scoped_lock below writes them back to L1 before the NoC reads them.
    CoreLocalMem<volatile uint32_t> tok = scale_scratch.local_mem();

    uint32_t block_scales[tile_h];  // tile_h is compile-time constant

#ifdef INPUT_TILE_LAYOUT
    constexpr uint32_t scale_page_words = scale_aligned_page_bytes / scale_bytes;
    constexpr uint32_t NO_ROW_TILE_OPEN = 0xFFFFFFFFu;  // sentinel: no row-tile open yet

    // Flush the accumulated scale rows for a row-tile over its owned column range [first_col, last_col].
    auto flush_scale = [&](uint32_t row_base, uint32_t n_rows, uint32_t first_col, uint32_t last_col) {
        const uint32_t run_bytes = (last_col - first_col + 1) * scale_bytes;
        for (uint32_t row_in_tile = 0; row_in_tile < n_rows; ++row_in_tile) {
            noc.async_write(
                scale_scratch,
                scale,
                run_bytes,
                {.offset_bytes = row_in_tile * scale_aligned_page_bytes + first_col * scale_bytes},
                {.page_id = row_base + row_in_tile, .offset_bytes = first_col * scale_bytes});
        }
        noc.async_write_barrier();  // scratch is reused by the next row-tile
    };

    const uint32_t global_block_end = block_offset + num_blocks;
    uint32_t current_row_tile = NO_ROW_TILE_OPEN;
    uint32_t output_row_base = 0, real_rows = 0, owned_first_col = 0, owned_last_col = 0;

    for (uint32_t global_block = block_offset; global_block < global_block_end; ++global_block) {
        const uint32_t row_tile = global_block / scale_blocks_per_row;
        const uint32_t col_block = global_block % scale_blocks_per_row;

        if (row_tile != current_row_tile) {
            if (current_row_tile != NO_ROW_TILE_OPEN) {
                flush_scale(output_row_base, real_rows, owned_first_col, owned_last_col);
            }
            // Map the row-tile to its batch and folded RM output rows (tile-padding rows skipped).
            const uint32_t batch = row_tile / row_tiles_per_batch;
            const uint32_t local_row_base = (row_tile % row_tiles_per_batch) * tile_h;
            output_row_base = batch * rows_per_batch + local_row_base;
            const uint32_t rows_left = rows_per_batch - local_row_base;
            real_rows = rows_left < tile_h ? rows_left : tile_h;
            current_row_tile = row_tile;
            owned_first_col = col_block;
        }
        owned_last_col = col_block;

        dfb_output_e4m3.wait_front(tiles_per_block);
        dfb_scale_tiles.wait_front(1);
        extract_first_column<face_h, face_w, FACE_ROWS, FACE_ROW_STRIDE>(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb_scale_tiles.get_read_ptr()), block_scales);

        const uint32_t col_byte_offset = col_block * block_w;
        for (uint32_t row_in_tile = 0; row_in_tile < real_rows; ++row_in_tile) {
            noc.async_write(
                dfb_output_e4m3,
                output_e4m3,
                output_e4m3_block_bytes,
                {.offset_bytes = row_in_tile * output_e4m3_block_bytes},
                {.page_id = output_row_base + row_in_tile, .offset_bytes = col_byte_offset});
            const uint32_t scale_idx = row_in_tile * scale_page_words + col_block;
            const auto scale_lock = scale_scratch.scoped_lock(scale_idx, 1);
            tok[scale_idx] = block_scales[row_in_tile];
        }
        noc.async_write_barrier();  // drain e4m3 writes before the CB page is reused
        dfb_output_e4m3.pop_front(tiles_per_block);
        dfb_scale_tiles.pop_front(1);
    }

    if (current_row_tile != NO_ROW_TILE_OPEN) {
        flush_scale(output_row_base, real_rows, owned_first_col, owned_last_col);
    }
#else
    constexpr uint32_t scale_row_bytes = scale_blocks_per_row * scale_bytes;

    const uint32_t blocks_per_row = width / block_w;  // H / 128
    const uint32_t total_blocks = num_rows * blocks_per_row;
    const uint32_t end_row = start_row + num_rows;
    uint32_t current_row = start_row;
    uint32_t current_col = 0;  // element offset within the current row

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const uint32_t base = blk * tile_h;
        const uint32_t remaining = total_blocks - base;
        const uint32_t real_in_block = remaining < tile_h ? remaining : tile_h;

        dfb_output_e4m3.wait_front(tiles_per_block);
        dfb_scale_tiles.wait_front(1);
        extract_first_column<face_h, face_w, FACE_ROWS, FACE_ROW_STRIDE>(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb_scale_tiles.get_read_ptr()), block_scales);

        uint32_t br = 0;  // block-local row
        while (br < real_in_block && current_row < end_row) {
            uint32_t block_idx_in_row = current_col / block_w;  // block index within the row
            uint32_t blocks_left_in_row = blocks_per_row - block_idx_in_row;
            uint32_t blocks_left_in_batch = real_in_block - br;
            uint32_t run = blocks_left_in_row < blocks_left_in_batch ? blocks_left_in_row : blocks_left_in_batch;

            // output_e4m3: write `run` contiguous 128-element blocks back to (current_row, current_col).
            noc.async_write(
                dfb_output_e4m3,
                output_e4m3,
                run * output_e4m3_block_bytes,
                {.offset_bytes = br * output_e4m3_block_bytes},
                {.page_id = current_row, .offset_bytes = current_col});
            // scale: stage this run's per-block scales into the token's scratch row.
            {
                const auto scale_lock = scale_scratch.scoped_lock(block_idx_in_row, run);
                for (uint32_t g = 0; g < run; ++g) {
                    tok[block_idx_in_row + g] = block_scales[br + g];
                }
            }
            br += run;
            current_col += run * block_w;
            if (current_col >= width) {  // token complete -> flush its full scale row (aligned)
                noc.async_write(scale_scratch, scale, scale_row_bytes, {.offset_bytes = 0}, {.page_id = current_row});
                noc.async_write_barrier();  // scratch is reused by the next token
                current_col = 0;
                ++current_row;
            }
        }
        noc.async_write_barrier();  // drain this block's output_e4m3 writes before the CB page is reused
        dfb_output_e4m3.pop_front(tiles_per_block);
        dfb_scale_tiles.pop_front(1);
    }
#endif
}
