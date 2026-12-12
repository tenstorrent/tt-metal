// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 fork of writer_unary_stick_layout_split_rows_multi_core_nd_shard.cpp. Identical dataflow;
// the output CB index becomes a dfb:: binding, and BOTH the destination (output) and source (input)
// TensorAccessors become tensor:: bindings (the dst_addr/src0_addr runtime args are gone — the writer
// reads the input shard page map to place output pages). The dead legacy CTAs at index 1
// (output_stick_size) and index 8 (input_single_tile_size) are dropped. The legacy copy is retained
// for the not-yet-ported nd-shard factories.

#include <stdint.h>
#include <array>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start_shard_id = get_arg(args::start_shard_id);

    constexpr uint32_t tile_height = get_arg(args::tile_height);
    constexpr uint32_t num_tiles_per_input_block = get_arg(args::num_tiles_per_input_block);
    constexpr uint32_t num_output_blocks_across_width = get_arg(args::num_output_blocks_across_width);
    constexpr uint32_t output_element_size = get_arg(args::output_element_size);
    constexpr uint32_t num_cols_per_input_block = get_arg(args::num_cols_per_input_block);
    constexpr uint32_t num_cols_per_output_block = get_arg(args::num_cols_per_output_block);
    constexpr uint32_t num_shards = get_arg(args::num_shards);
    constexpr uint32_t num_cores = get_arg(args::num_cores);
    constexpr uint32_t num_tiles_per_row = get_arg(args::num_tiles_per_row);
    constexpr uint32_t tile_width = get_arg(args::tile_width);
    constexpr uint32_t output_tensor_width = get_arg(args::output_tensor_width);
    constexpr uint32_t input_rows_per_plane = get_arg(args::input_rows_per_plane);
    constexpr uint32_t output_rows_per_plane = get_arg(args::output_rows_per_plane);

    const auto accessor_dst = TensorAccessor(tensor::output);
    const auto accessor_src = TensorAccessor(tensor::input);

    Noc noc;
    DataflowBuffer cb_out(dfb::out);

    auto write_tiles_in_current_block = [&](uint32_t output_row_start,
                                            uint32_t width_wise_output_block_start_index,
                                            uint32_t num_unpadded_cols_per_input_block,
                                            uint32_t num_cols_already_processed_in_first_output_block,
                                            uint32_t num_rows_to_write) {
        cb_out.wait_front(num_tiles_per_input_block);

        for (uint32_t j = 0; j < num_rows_to_write; ++j) {
            const uint32_t row_src_offset = j * num_cols_per_input_block * output_element_size;

            uint32_t num_rows_already_processed = output_row_start + j;
            uint32_t num_pages_already_processed_in_previous_rows =
                num_rows_already_processed * num_output_blocks_across_width;
            uint32_t output_page_id =
                num_pages_already_processed_in_previous_rows + width_wise_output_block_start_index;

            uint32_t num_cols_remaining_in_current_output_block =
                num_cols_per_output_block - num_cols_already_processed_in_first_output_block;
            uint32_t output_offset_within_page_in_bytes =
                num_cols_already_processed_in_first_output_block * output_element_size;

            uint32_t num_input_cols_processed = 0;
            uint32_t col_src_offset = 0;
            while (num_input_cols_processed < num_unpadded_cols_per_input_block) {
                uint32_t num_cols_to_write = std::min(
                    num_unpadded_cols_per_input_block - num_input_cols_processed,
                    num_cols_remaining_in_current_output_block);
                uint32_t num_bytes_to_write = num_cols_to_write * output_element_size;

                noc.async_write(
                    cb_out,
                    accessor_dst,
                    num_bytes_to_write,
                    {.offset_bytes = row_src_offset + col_src_offset},
                    {.page_id = output_page_id, .offset_bytes = output_offset_within_page_in_bytes});

                num_input_cols_processed += num_cols_to_write;
                col_src_offset += num_bytes_to_write;
                output_page_id++;
                num_cols_remaining_in_current_output_block = num_cols_per_output_block;
                output_offset_within_page_in_bytes = 0;
            }
        }

        noc.async_write_barrier();
        cb_out.pop_front(num_tiles_per_input_block);
    };

    for (uint32_t shard_id = start_shard_id; shard_id < num_shards; shard_id += num_cores) {
        auto shard_pages = accessor_src.shard_pages(shard_id);
        for (auto page_iter = shard_pages.begin(); page_iter != shard_pages.end();
             page_iter += num_tiles_per_input_block) {
            uint32_t page_id = page_iter->page_id();
            uint32_t height_wise_input_block_index = page_id / num_tiles_per_row;
            uint32_t tile_index_width = page_id % num_tiles_per_row;
            uint32_t width_wise_input_block_index = tile_index_width / num_tiles_per_input_block;

            uint32_t num_unpadded_cols_per_input_block = num_cols_per_input_block;
            uint32_t last_column_tensor_index_in_block =
                (tile_index_width + num_tiles_per_input_block) * tile_width - 1;
            if (last_column_tensor_index_in_block >= output_tensor_width) {
                num_unpadded_cols_per_input_block = (output_tensor_width - tile_index_width * tile_width);
            }
            // Map the block's first padded input row to an output row plane by plane. The output may have fewer rows
            // per plane than the padded input, so a tile row can start past the end of its output plane (write no
            // rows, but still consume the block) or straddle it (write only the rows that exist).
            uint32_t first_input_row = height_wise_input_block_index * tile_height;
            uint32_t plane_index = first_input_row / input_rows_per_plane;
            uint32_t row_in_plane = first_input_row % input_rows_per_plane;
            uint32_t num_rows_to_write = 0;
            if (row_in_plane < output_rows_per_plane) {
                num_rows_to_write = std::min<uint32_t>(tile_height, output_rows_per_plane - row_in_plane);
            }
            uint32_t output_row_start = plane_index * output_rows_per_plane + row_in_plane;
            uint32_t input_block_global_col_index = width_wise_input_block_index * num_cols_per_input_block;
            uint32_t width_wise_output_block_start_index = input_block_global_col_index / num_cols_per_output_block;
            uint32_t num_cols_already_processed_in_first_output_block =
                input_block_global_col_index % num_cols_per_output_block;
            write_tiles_in_current_block(
                output_row_start,
                width_wise_output_block_start_index,
                num_unpadded_cols_per_input_block,
                num_cols_already_processed_in_first_output_block,
                num_rows_to_write);
        }
    }
}
