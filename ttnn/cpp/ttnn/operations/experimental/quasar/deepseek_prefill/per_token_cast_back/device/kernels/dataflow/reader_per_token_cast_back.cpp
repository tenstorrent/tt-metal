// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader for per_token_cast_back. Streams the core's rows as a flat sequence of 128-element scale
// blocks; a block is tile_h consecutive scale blocks (tiles_per_block tiles after tilize). Per block:
//   - input_e4m3: read each bank-contiguous run of scale blocks into the input_e4m3 DFB with a single
//     NoC async read (mirrors the writer);
//   - scale: read the (few) tokens spanned by the block as full, page-aligned scale rows into a
//     reader-private scratch (whole-row reads keep the L1 destination congruent mod 64 with the
//     64-aligned DRAM page), then build the single bcast operand tile whose column 0 row r = the
//     scale of block row r = scale[token_r][block_r] (face-aware). The compute multiplies each
//     block row by its column-0 scale.
//
// The core's block range is chosen two ways (TOKEN_COUNT_AWARE define):
//   * plain  : the host passes start_row / num_rows / num_blocks as runtime args.
//   * token_count_aware : this kernel reads the per-expert region offsets / token counts / global-expert-idx
//              table from DRAM, computes the valid prefix length total_valid_rows, derives its own
//              balanced tile-row slice from (core_id, num_cores), and publishes num_blocks to the
//              compute kernel via the loop_count mailbox. The scale may be read from the int32 metadata
//              tail (scale_col_offset).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/scratchpad.h"
#include "experimental/kernel_args.h"

void kernel_main() {
#ifdef TOKEN_COUNT_AWARE
    uint32_t core_id = get_arg(args::core_id);
    uint32_t width = get_arg(args::width);  // H (elements per row)
#else
    uint32_t num_blocks = get_arg(args::num_blocks);
    uint32_t start_row = get_arg(args::start_row);  // absolute first row of this core's stream
    uint32_t num_rows = get_arg(args::num_rows);    // rows owned by this core
    uint32_t width = get_arg(args::width);          // H (elements per row)
#endif

    constexpr uint32_t input_e4m3_block_bytes = get_arg(args::input_e4m3_block_bytes);      // 128 (1 byte/elem)
    constexpr uint32_t scale_aligned_page_bytes = get_arg(args::scale_aligned_page_bytes);  // aligned row footprint
    // Tile / face dims from the tensor's tile spec.
    constexpr uint32_t tile_h = get_arg(args::tile_h);
    constexpr uint32_t tile_w = get_arg(args::tile_w);
    constexpr uint32_t face_h = get_arg(args::face_h);
    constexpr uint32_t face_w = get_arg(args::face_w);
#ifdef TOKEN_COUNT_AWARE
    constexpr uint32_t num_cores = get_arg(args::num_cores);
    constexpr uint32_t experts_per_chip = get_arg(args::experts_per_chip);
    // Element offset of the scale tail within each scale-source row. 0 for a plain (M, H/128) scale
    // tensor; = metadata_len - H/128 (skip the routing header) for the metadata path.
    constexpr uint32_t scale_col_offset = get_arg(args::scale_col_offset);
    constexpr uint32_t max_dispatch_buffer_tokens = get_arg(args::max_dispatch_buffer_tokens);
#else
    // Plain path: the scale is a FLOAT32 (M, H/128) tensor read from column 0.
    constexpr uint32_t scale_col_offset = 0;
#endif
    constexpr uint32_t block_w = 128;
    constexpr uint32_t tiles_per_block = block_w / tile_w;
    constexpr uint32_t face_elems = face_h * face_w;                                        // fp32 per face
    constexpr uint32_t faces_per_row = tile_w / face_w;                                     // face columns per tile
    constexpr uint32_t FACE_ROWS = tile_h / face_h;                                         // face rows per tile
    constexpr uint32_t FACE_ROW_STRIDE_BYTES = faces_per_row * face_elems * sizeof(float);  // per face row
    constexpr uint32_t FACE_W_BYTES = face_w * sizeof(float);                               // per in-face row

    const auto input_e4m3 = TensorAccessor(tensor::input_e4m3);
    const auto scale = TensorAccessor(tensor::scale);
    Noc noc;
    DataflowBuffer dfb_input_e4m3(dfb::input_e4m3);
    DataflowBuffer dfb_scale_bcast_fp32(dfb::scale_bcast_fp32);
    // Reader-private scratch: up to tile_h tokens' full scale rows (one slot per token in a block).
    Scratchpad<volatile uint32_t> scale_scratch(scratch::scale_scratch);

    const uint32_t blocks_per_row = width >> 7;  // H / 128 (block_w = 128); one-time shift

#ifdef TOKEN_COUNT_AWARE
    const auto region = TensorAccessor(tensor::region);
    const auto counts = TensorAccessor(tensor::counts);
    const auto table = TensorAccessor(tensor::table);
    DataflowBuffer dfb_loop_count(dfb::loop_count);
    Scratchpad<volatile uint32_t> region_ptr(scratch::region_scratch);
    Scratchpad<volatile uint32_t> counts_ptr(scratch::counts_scratch);
    Scratchpad<volatile uint32_t> table_ptr(scratch::table_scratch);

    // --- Read the three metadata vectors (small, 1 page each) into private L1 scratch. ---
    noc.async_read(region, region_ptr, region.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(counts, counts_ptr, counts.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(table, table_ptr, table.get_aligned_page_size(), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();

    // Valid prefix length = max over local expert slots of (region_ptr[g] + ceil_tile(counts_ptr[g])),
    // where g = table_ptr[local_slot].
    uint32_t total_valid_rows = 0;
    {
        // On Quasar DM the scratchpads are read through the data cache; the locks invalidate it after the NoC read.
        const auto region_lock = region_ptr.scoped_lock(0, region_ptr.size());
        const auto counts_lock = counts_ptr.scoped_lock(0, counts_ptr.size());
        const auto table_lock = table_ptr.scoped_lock(0, table_ptr.size());
        for (uint32_t local_slot = 0; local_slot < experts_per_chip; ++local_slot) {
            const uint32_t global_expert_id = table_ptr[local_slot];
            const uint32_t token_count = counts_ptr[global_expert_id];
            const uint32_t token_count_ceil = ((token_count + tile_h - 1) / tile_h) * tile_h;
            const uint32_t region_end = region_ptr[global_expert_id] + token_count_ceil;
            if (region_end > total_valid_rows) {
                total_valid_rows = region_end;
            }
        }
    }

    if (total_valid_rows > max_dispatch_buffer_tokens) {
        total_valid_rows = max_dispatch_buffer_tokens;
    }

    // Split the work across the cores: this core takes a contiguous slice of the flattened compute-block space.
    const uint32_t total_tile_rows = total_valid_rows / tile_h;
    const uint32_t total_compute_blocks = total_tile_rows * blocks_per_row;
    const uint32_t cb_start = (total_compute_blocks * core_id) / num_cores;
    const uint32_t cb_end = (total_compute_blocks * (core_id + 1)) / num_cores;
    const uint32_t num_blocks = cb_end - cb_start;
    // Flattened scale-block indices (tile_h scale-blocks per compute-block). One-time div/mod only.
    const uint32_t start_flat = cb_start * tile_h;
    const uint32_t end_flat = cb_end * tile_h;  // exclusive
    const uint32_t start_row = start_flat / blocks_per_row;
    const uint32_t start_col = start_flat % blocks_per_row;
    const uint32_t end_row = (end_flat == 0) ? 0 : ((end_flat - 1) / blocks_per_row) + 1;
    const uint32_t total_blocks = num_blocks * tile_h;  // per-core scale-blocks (exact multiple of tile_h)

    // Publish num_blocks to the compute kernel (read via read_tile_value on the TRISCs).
    dfb_loop_count.reserve_back(1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb_loop_count.get_write_ptr())[0] = num_blocks;
    dfb_loop_count.push_back(1);
#else
    // num_blocks / start_row / num_rows come from the host runtime args read above.
    const uint32_t start_col = 0;
    const uint32_t total_blocks = num_rows * blocks_per_row;
    const uint32_t end_row = start_row + num_rows;
#endif

    // Persistent (row, block_idx) cursor over the flat block stream: no per-block div/mod (expensive
    // on the Baby RISC-V); advance block_idx by the run and reset to the next row with a conditional.
    uint32_t current_row = start_row;
    uint32_t block_idx_in_row = start_col;

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const uint32_t base = blk * tile_h;
        const uint32_t remaining = total_blocks - base;
        const uint32_t real_in_block = remaining < tile_h ? remaining : tile_h;
        const uint32_t block_start_row = current_row;
        const uint32_t block_start_idx = block_idx_in_row;

        // --- input_e4m3: fill the block as [tile_h scale-block rows x 128] via bank-contiguous runs ---
        dfb_input_e4m3.reserve_back(tiles_per_block);
        uint32_t last_row = current_row;  // row of the last run = the block's last token
        {
            uint32_t row = current_row;
            uint32_t block_idx = block_idx_in_row;
            uint32_t slot = 0;
            while (slot < real_in_block && row < end_row) {
                uint32_t blocks_left_in_row = blocks_per_row - block_idx;
                uint32_t slots_left = real_in_block - slot;
                uint32_t run = blocks_left_in_row < slots_left ? blocks_left_in_row : slots_left;
                noc.async_read(
                    input_e4m3,
                    dfb_input_e4m3,
                    run * input_e4m3_block_bytes,
                    {.page_id = row, .offset_bytes = block_idx * input_e4m3_block_bytes},
                    {.offset_bytes = slot * input_e4m3_block_bytes});
                last_row = row;
                slot += run;
                block_idx += run;
                if (block_idx >= blocks_per_row) {  // run never crosses a row boundary, so this is exact
                    block_idx = 0;
                    ++row;
                }
            }
            current_row = row;  // advance the persistent cursor for the next block
            block_idx_in_row = block_idx;
        }

        // --- scale: read the tokens spanned by this block as full page-aligned rows ---
        for (uint32_t t = block_start_row; t <= last_row; ++t) {
            noc.async_read(
                scale,
                scale_scratch,
                scale_aligned_page_bytes,
                {.page_id = t},
                {.offset_bytes = (t - block_start_row) * scale_aligned_page_bytes});
        }
        noc.async_read_barrier();
        // On Quasar DM the scratch is read through the data cache; the lock invalidates it after the NoC read.
        const auto scale_lock = scale_scratch.scoped_lock(
            0, (last_row - block_start_row + 1) * (scale_aligned_page_bytes / sizeof(uint32_t)));

        // --- build the bcast operand: column 0 row r = scale[token_r][block_r] (face-aware walk) ---
        // (tok_off, block_idx_b) cursor walks the block rows in face order -> no per-row div/mod.
        dfb_scale_bcast_fp32.reserve_back(1);
        CoreLocalMem<volatile uint32_t> scratch_mem = scale_scratch.local_mem();
        CoreLocalMem<volatile uint32_t> page(dfb_scale_bcast_fp32.get_write_ptr());
        uint32_t tok_off = 0;  // (token - block_start_row) * scale_aligned_page_bytes
        uint32_t block_idx_b = block_start_idx;
        uint32_t s = 0;
        uint32_t face_base_off = 0;
        for (uint32_t fr = 0; fr < FACE_ROWS; ++fr) {
            uint32_t col0_off = face_base_off;
            for (uint32_t r = 0; r < face_h; ++r) {
                if (s < real_in_block) {
                    page[col0_off >> 2] = scratch_mem[(tok_off >> 2) + scale_col_offset + block_idx_b];
                    ++block_idx_b;
                    if (block_idx_b >= blocks_per_row) {
                        block_idx_b = 0;
                        tok_off += scale_aligned_page_bytes;
                    }
                }
                col0_off += FACE_W_BYTES;
                ++s;
            }
            face_base_off += FACE_ROW_STRIDE_BYTES;
        }
        dfb_scale_bcast_fp32.push_back(1);
        dfb_input_e4m3.push_back(tiles_per_block);
    }
}
