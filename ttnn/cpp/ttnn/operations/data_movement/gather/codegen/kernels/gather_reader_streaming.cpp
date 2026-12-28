// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gather reader – streaming mode (NCRISC).
// For large Wt_input where the full input row cannot fit in SRAM alongside a
// Wt_index-deep output DFB (see _interleaved_fits_l1).
//
// Work is split by Wt_index across cores (not Ht like the row-buffered mode).
// Each core processes a strided subset of output columns across ALL Ht rows.
//
// For each assigned index tile:
//   1. Read the index tile from DRAM
//   2. For each chunk_tiles-deep block of the input row (streamed by the writer):
//      - Scan all 1024 index elements (with read_needed_only, blocks after the
//        first scan only the valid region)
//      - If the index lands in this block, copy the value to output
//      - Otherwise skip
//   3. Push completed output tile
//
// The scan is repeated once per block, so chunk_tiles (as many input pages as
// SRAM affords) is what separates this from the row-buffered reader's single
// scan. It still trades bandwidth (re-reading the row per index tile) for SRAM.

#include "codegen_gather_common.hpp"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "experimental/kernel_args.h"
#include <cstdint>
#include <optional>

void kernel_main() {
    // Runtime args
    const uint32_t core_loop_count = get_arg(args::core_loop_count);
    const uint32_t tile_width = get_arg(args::tile_width);
    const uint32_t tile_height = get_arg(args::tile_height);
    const uint32_t core_id = get_arg(args::core_id);

    // Compile-time args
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Wt_input = get_arg(args::Wt_input);
    constexpr uint32_t Wt_index = get_arg(args::Wt_index);
    constexpr uint32_t num_cores = get_arg(args::num_cores);
    constexpr uint32_t index_valid_h_last = get_arg(args::index_valid_h_last);
    constexpr uint32_t index_valid_w_last = get_arg(args::index_valid_w_last);
    constexpr uint32_t index_ht_per_batch = get_arg(args::index_ht_per_batch);
    constexpr uint32_t chunk_tiles = get_arg(args::chunk_tiles);

    constexpr uint32_t one_tile = 1;
    constexpr uint32_t n_chunks = (Wt_input + chunk_tiles - 1) / chunk_tiles;
    const uint32_t tile_width_mask = tile_width - 1;

    // Index tensor accessor
    constexpr uint32_t index_tile_bytes = get_tile_size(dfb::index);
    const auto index_accessor = TensorAccessor(tensor::index);

    Noc noc;
    DataflowBuffer input_buffer(dfb::input);
    DataflowBuffer index_buffer(dfb::index);
    DataflowBuffer output_buffer(dfb::output);

    // Data format sizes for element-level access
    constexpr uint32_t input_df_size = get_tile_size(dfb::input) / get_tile_hw(dfb::input);
    constexpr uint32_t index_df_size = index_tile_bytes / get_tile_hw(dfb::index);
    constexpr uint32_t output_df_size = get_tile_size(dfb::output) / get_tile_hw(dfb::output);

    constexpr uint32_t face_size = 16;
    constexpr uint32_t FACE_SIZE_MASK = face_size - 1;
    constexpr uint32_t tile_faces = 2;

    // Set by the host, with the "needed" DFB bound, only for a narrow index (see gather_needed_mask_bytes): the
    // reader marks the input tiles each index tile uses and the writer reads only those into each block.
    constexpr bool read_needed_only = get_arg(args::read_needed_only) != 0;
    std::optional<DataflowBufferAnyPattern> needed_buffer;
    if constexpr (read_needed_only) {
        needed_buffer.emplace(*dfb::get_token_if_present<"needed">());
    }

    // Column-tile id must restart at core_id for EACH tile-row h: this core owns
    // the strided columns {core_id, core_id+num_cores, ...} within every row, and
    // the DRAM tile id is h*Wt_* + column. A single running counter (not reset per
    // h) drifts past Wt_index after the first row, reading/writing the wrong row's
    // tiles — garbage for Ht>1 (root cause of the >60-tile gather corruption).
    for (uint32_t h = 0; h < Ht; h++) {
        const uint32_t h_in_batch = h % index_ht_per_batch;
        const uint32_t valid_h = (h_in_batch == index_ht_per_batch - 1) ? index_valid_h_last : tile_height;
        uint32_t current_index_tile_id = core_id;
        for (uint32_t core_loop = 0; core_loop < core_loop_count; core_loop++) {
            const uint32_t valid_w = (current_index_tile_id == Wt_index - 1) ? index_valid_w_last : tile_width;
            // Read one index tile from DRAM
            index_buffer.reserve_back(one_tile);
            noc.async_read(
                index_accessor,
                index_buffer,
                index_tile_bytes,
                {.page_id = h * Wt_index + current_index_tile_id, .offset_bytes = 0},
                {.offset_bytes = 0});
            noc.async_read_barrier();
            index_buffer.push_back(one_tile);
            index_buffer.wait_front(one_tile);

            if constexpr (read_needed_only) {
                needed_buffer->reserve_back(one_tile);
                mark_needed_input_tiles<Wt_input>(
                    needed_buffer->get_write_ptr(),
                    index_buffer.get_read_ptr(),
                    index_df_size,
                    valid_h,
                    valid_w,
                    tile_height,
                    tile_width);
                needed_buffer->push_back(one_tile);
            }

            output_buffer.reserve_back(one_tile);

            // Walk the input row one resident block at a time, gathering the elements that
            // land in each block. The output tile stays reserved across all blocks: every
            // element's index falls in exactly one block, so each output position is
            // written exactly once.
            for (uint32_t chunk = 0; chunk < n_chunks; chunk++) {
                const uint32_t chunk_first_tile = chunk * chunk_tiles;
                // The writer always pushes a full chunk_tiles-deep block (tail padded), so
                // this matches its push cadence and leaves the DFB empty for the next block.
                input_buffer.wait_front(chunk_tiles);

                const uint32_t input_l1 = input_buffer.get_read_ptr();
                const uint32_t index_l1 = index_buffer.get_read_ptr();
                const uint32_t output_l1 = output_buffer.get_write_ptr();

                // Padding entries read index 0, which lies in block 0, so later blocks scan only the valid region.
                if constexpr (read_needed_only) {
                    if (chunk > 0) {
                        for (uint32_t row = 0; row < valid_h; ++row) {
                            const uint32_t i = row >> 4;
                            const uint32_t k = row & FACE_SIZE_MASK;
                            for (uint32_t col = 0; col < valid_w; ++col) {
                                const uint32_t count = i * (2 * face_size * face_size) +
                                                       (col >> 4) * (face_size * face_size) + k * face_size +
                                                       (col & FACE_SIZE_MASK);
                                const uint32_t global_index = get_value_from_tile(index_l1, count, index_df_size);
                                const uint32_t tile_in_chunk =
                                    (global_index >> __builtin_ctz(tile_width)) - chunk_first_tile;
                                if (tile_in_chunk >= chunk_tiles) {
                                    continue;
                                }
                                const uint32_t index_in_local_tile = global_index & tile_width_mask;
                                const uint32_t which_row = index_in_local_tile >> __builtin_ctz(face_size);
                                const uint32_t which_col = index_in_local_tile & FACE_SIZE_MASK;
                                const uint32_t local_index = tile_in_chunk * (tile_width * tile_height) +
                                                             which_row * (face_size * face_size) + k * face_size +
                                                             which_col + i * (tile_width * face_size);
                                const uint32_t value = get_value_from_tile(input_l1, local_index, input_df_size);
                                write_value_to_tile(output_l1, count, output_df_size, value);
                            }
                        }
                        input_buffer.pop_front(chunk_tiles);
                        continue;
                    }
                }

                // Scan all elements in the index tile, copy those pointing into this block
                uint32_t count = 0;
                for (uint32_t i = 0; i < tile_faces; ++i) {
                    for (uint32_t j = 0; j < tile_faces; ++j) {
                        for (uint32_t k = 0; k < face_size; ++k) {
                            for (uint32_t l = 0; l < face_size; l++) {
                                const uint32_t row_in_tile = i * face_size + k;
                                const uint32_t col_in_tile = j * face_size + l;
                                const uint32_t global_index = (row_in_tile < valid_h && col_in_tile < valid_w)
                                                                  ? get_value_from_tile(index_l1, count, index_df_size)
                                                                  : 0;

                                // Unsigned wrap folds "before this block" into the same >= test.
                                const uint32_t tile_in_chunk =
                                    (global_index >> __builtin_ctz(tile_width)) - chunk_first_tile;

                                if (tile_in_chunk >= chunk_tiles) {
                                    count++;
                                    continue;
                                }

                                const uint32_t index_in_local_tile = global_index & tile_width_mask;
                                const uint32_t which_row = index_in_local_tile >> __builtin_ctz(face_size);
                                const uint32_t which_col = index_in_local_tile & FACE_SIZE_MASK;

                                const uint32_t local_index = tile_in_chunk * (tile_width * tile_height) +
                                                             which_row * (face_size * face_size) + k * face_size +
                                                             which_col + i * (tile_width * face_size);

                                const uint32_t value = get_value_from_tile(input_l1, local_index, input_df_size);
                                write_value_to_tile(output_l1, count, output_df_size, value);
                                count++;
                            }
                        }
                    }
                }
                // Release the block so the writer can refill the DFB
                input_buffer.pop_front(chunk_tiles);
            }  // chunk loop

            output_buffer.push_back(one_tile);
            index_buffer.pop_front(one_tile);
            current_index_tile_id += num_cores;
        }  // core_loop
    }  // Ht loop
}
