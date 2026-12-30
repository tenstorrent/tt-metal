// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer for the input_e4m3 -> fp32/bf16 pipeline. The compute produces, per block, a
// [tile_h scale-block rows x 128] row-major output (tiles_per_block tiles). The writer walks the
// same flat scale-block stream as the reader and writes each bank-contiguous run back to its row at
// the current block column offset with one NoC async write.
//
// The core's block range is chosen two ways (TOKEN_COUNT_AWARE define):
//   * plain  : the host passes start_row / num_rows / num_blocks as runtime args.
//   * token_count_aware : this kernel reads the per-expert region offsets / token counts / global-expert-idx
//              table, computes total_valid_rows, and takes the same balanced tile-row slice as the
//              reader (identical (core_id, num_cores) formula), so its output DFB is drained by exactly
//              its own writer. Only the valid prefix rows are written; the garbage tail is left untouched.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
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

    constexpr uint32_t out_block_bytes = get_arg(args::out_block_bytes);  // 128 * out_elem_size
    constexpr uint32_t tile_h = get_arg(args::tile_h);
    constexpr uint32_t tiles_per_block = get_arg(args::tiles_per_block);  // tiles per block (= 4 for 32-wide tiles)
#ifdef TOKEN_COUNT_AWARE
    constexpr uint32_t num_cores = get_arg(args::num_cores);
    constexpr uint32_t experts_per_chip = get_arg(args::experts_per_chip);
    constexpr uint32_t max_dispatch_buffer_tokens = get_arg(args::max_dispatch_buffer_tokens);
#endif

    const auto dst = TensorAccessor(tensor::dst);
    Noc noc;
    DataflowBuffer dfb_out(dfb::out);

    const uint32_t blocks_per_row = width >> 7;  // H / 128; one-time shift

#ifdef TOKEN_COUNT_AWARE
    const auto region = TensorAccessor(tensor::region);
    const auto counts = TensorAccessor(tensor::counts);
    const auto table = TensorAccessor(tensor::table);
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

    // Balanced split over the FLATTENED compute-block space (identical formula to the reader), so the
    // reader/compute/writer on the same core agree on the exact (start_row, start_col) .. flattened range.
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
#else
    // num_blocks / start_row / num_rows come from the host runtime args read above.
    const uint32_t start_col = 0;
    const uint32_t total_blocks = num_rows * blocks_per_row;
    const uint32_t end_row = start_row + num_rows;
#endif

    // Persistent (row, block_idx) cursor over the flat block stream: no per-run div/mod (expensive on
    // the Baby RISC-V); advance block_idx by the run and reset to the next row with a conditional.
    uint32_t current_row = start_row;
    uint32_t block_idx_in_row = start_col;

    for (uint32_t blk = 0; blk < num_blocks; ++blk) {
        const uint32_t base = blk * tile_h;
        const uint32_t remaining = total_blocks - base;
        const uint32_t real_in_block = remaining < tile_h ? remaining : tile_h;

        dfb_out.wait_front(tiles_per_block);
        uint32_t slot = 0;
        while (slot < real_in_block && current_row < end_row) {
            uint32_t blocks_left_in_row = blocks_per_row - block_idx_in_row;
            uint32_t slots_left = real_in_block - slot;
            uint32_t run = blocks_left_in_row < slots_left ? blocks_left_in_row : slots_left;
            noc.async_write(
                dfb_out,
                dst,
                run * out_block_bytes,
                {.offset_bytes = slot * out_block_bytes},
                {.page_id = current_row, .offset_bytes = block_idx_in_row * out_block_bytes});
            slot += run;
            block_idx_in_row += run;
            if (block_idx_in_row >= blocks_per_row) {  // run never crosses a row boundary, so this is exact
                block_idx_in_row = 0;
                ++current_row;
            }
        }
        noc.async_write_barrier();
        dfb_out.pop_front(tiles_per_block);
    }
}
