// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Gather reader (NCRISC): reads index tiles from DRAM, performs element-level
// SRAM gather from input data (already loaded by writer into dfb::input),
// and pushes output tiles to dfb::output for the writer to flush to DRAM.
//
// dim=-1 path: each "row" is one tile-row (Ht index). For each row the writer
// has loaded Wt_input data tiles into dfb::input. We iterate over Wt_index index
// tiles, and for each element in the index tile we look up the corresponding
// element in the data tiles and write it to the output tile.
//
// Multicore: work is split by Ht rows. Each core processes core_loop_count
// rows using a strided pattern: row = core_loop * num_cores + core_id.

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
    constexpr uint32_t Wt_input = get_arg(args::Wt_input);
    constexpr uint32_t Wt_index = get_arg(args::Wt_index);
    constexpr uint32_t num_cores = get_arg(args::num_cores);
    constexpr uint32_t index_valid_h_last = get_arg(args::index_valid_h_last);
    constexpr uint32_t index_valid_w_last = get_arg(args::index_valid_w_last);
    constexpr uint32_t index_ht_per_batch = get_arg(args::index_ht_per_batch);

    constexpr uint32_t one_tile = 1;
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
    // reader marks the input tiles each index tile uses and the writer reads only those.
    constexpr bool read_needed_only = get_arg(args::read_needed_only) != 0;
    std::optional<DataflowBufferAnyPattern> needed_buffer;
    if constexpr (read_needed_only) {
        needed_buffer.emplace(*dfb::get_token_if_present<"needed">());
    }
    static_assert(!read_needed_only || Wt_index == 1, "the needed mask covers one index tile per row");

    for (uint32_t core_loop = 0; core_loop < core_loop_count; core_loop++) {
        const uint32_t h = core_loop * num_cores + core_id;
        const uint32_t h_in_batch = h % index_ht_per_batch;
        const uint32_t valid_h = (h_in_batch == index_ht_per_batch - 1) ? index_valid_h_last : tile_height;

        for (uint32_t w = 0; w < Wt_index; w++) {
            const uint32_t valid_w = (w == Wt_index - 1) ? index_valid_w_last : tile_width;
            // Read one index tile from DRAM
            index_buffer.reserve_back(one_tile);
            noc.async_read(
                index_accessor,
                index_buffer,
                index_tile_bytes,
                {.page_id = h * Wt_index + w, .offset_bytes = 0},
                {.offset_bytes = 0});
            noc.async_read_barrier();
            index_buffer.push_back(one_tile);

            if constexpr (read_needed_only) {
                index_buffer.wait_front(one_tile);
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

            // Wait for input data row (loaded by writer) and index tile
            input_buffer.wait_front(Wt_input);
            index_buffer.wait_front(one_tile);
            output_buffer.reserve_back(one_tile);

            const uint32_t input_l1 = input_buffer.get_read_ptr();
            const uint32_t index_l1 = index_buffer.get_read_ptr();
            const uint32_t output_l1 = output_buffer.get_write_ptr();

            // Element-level gather: iterate over all elements in the index tile.
            // The valid_h/valid_w bounds check is hoisted out of the element loop:
            // on the in-order baby RISC the per-element compare+select is a
            // measurable fraction of the gather-address math it sits inside, and
            // nearly every tile is full.
            const bool full_tile = (valid_h == tile_height) && (valid_w == tile_width);
            uint32_t count = 0;
            if (full_tile) {
                for (uint32_t i = 0; i < tile_faces; ++i) {
                    for (uint32_t j = 0; j < tile_faces; ++j) {
                        for (uint32_t k = 0; k < face_size; ++k) {
                            for (uint32_t l = 0; l < face_size; l++) {
                                const uint32_t global_index = get_value_from_tile(index_l1, count, index_df_size);

                                // Bound reads to dfb::input's allocated Wt_input tiles to prevent
                                // an out-of-bounds SRAM load (#55819). Invalid-index output remains
                                // unspecified, including reads of logical input padding. Streaming
                                // instead skips indices that do not match the current chunk.
                                // The pow2 form folds to a constant at Wt_input == 1, where the compare
                                // is a measurable fraction of the element loop.
                                uint32_t tile_idx = global_index >> __builtin_ctz(tile_width);
                                if constexpr ((Wt_input & (Wt_input - 1)) == 0) {
                                    tile_idx &= (Wt_input - 1);
                                } else if (tile_idx >= Wt_input) {
                                    tile_idx = Wt_input - 1;
                                }
                                const uint32_t index_in_local_tile = global_index & tile_width_mask;
                                const uint32_t which_row = index_in_local_tile >> __builtin_ctz(face_size);
                                const uint32_t which_col = index_in_local_tile & FACE_SIZE_MASK;

                                const uint32_t local_index = tile_idx * (tile_width * tile_height) +
                                                             which_row * (face_size * face_size) + k * face_size +
                                                             which_col + i * (tile_width * face_size);

                                const uint32_t value = get_value_from_tile(input_l1, local_index, input_df_size);
                                write_value_to_tile(output_l1, count, output_df_size, value);
                                count++;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = 0; i < tile_faces; ++i) {
                    for (uint32_t j = 0; j < tile_faces; ++j) {
                        for (uint32_t k = 0; k < face_size; ++k) {
                            for (uint32_t l = 0; l < face_size; l++) {
                                // Read the global index value from the index tile
                                const uint32_t row_in_tile = i * face_size + k;
                                const uint32_t col_in_tile = j * face_size + l;
                                const uint32_t global_index = (row_in_tile < valid_h && col_in_tile < valid_w)
                                                                  ? get_value_from_tile(index_l1, count, index_df_size)
                                                                  : 0;

                                // Map global_index to local_index in tiled layout:
                                // tile_idx = which input tile along W
                                // index_in_local_tile = position within that tile
                                // Bound reads to the allocated input tiles, not the logical axis.
                                // Invalid-index output remains unspecified (#55819).
                                // The pow2 form folds to a constant at Wt_input == 1, where the compare
                                // is a measurable fraction of the element loop.
                                uint32_t tile_idx = global_index >> __builtin_ctz(tile_width);
                                if constexpr ((Wt_input & (Wt_input - 1)) == 0) {
                                    tile_idx &= (Wt_input - 1);
                                } else if (tile_idx >= Wt_input) {
                                    tile_idx = Wt_input - 1;
                                }
                                const uint32_t index_in_local_tile = global_index & tile_width_mask;
                                const uint32_t which_row = index_in_local_tile >> __builtin_ctz(face_size);
                                const uint32_t which_col = index_in_local_tile & FACE_SIZE_MASK;

                                const uint32_t local_index = tile_idx * (tile_width * tile_height) +
                                                             which_row * (face_size * face_size) + k * face_size +
                                                             which_col + i * (tile_width * face_size);

                                // Gather: read from input, write to output
                                const uint32_t value = get_value_from_tile(input_l1, local_index, input_df_size);
                                write_value_to_tile(output_l1, count, output_df_size, value);
                                count++;
                            }
                        }
                    }
                }
            }

            output_buffer.push_back(one_tile);
            index_buffer.pop_front(one_tile);
        }  // Wt_index loop

        // Done with this row's input data
        input_buffer.pop_front(Wt_input);
    }  // core_loop loop
}
