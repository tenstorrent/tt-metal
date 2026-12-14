// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * This kernel writes tiles from the output buffer to interleaved dram.
 */

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    constexpr uint32_t block_size = get_arg(args::block_size);
    constexpr uint32_t head_dim_tiles = get_arg(args::head_dim_tiles);
    constexpr uint32_t num_heads = get_arg(args::num_heads);
    constexpr uint32_t num_tile_rows = get_arg(args::num_tile_rows);

    const uint32_t tile_row_start = get_arg(args::tile_row_start);
    const uint32_t tile_row_end = get_arg(args::tile_row_end);

    const auto output_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer dfb_output(dfb::output);

    const uint32_t tile_bytes = dfb_output.get_tile_size();

    constexpr uint32_t head_stride = num_tile_rows * head_dim_tiles;

    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        uint32_t head_idx = 0;
        uint32_t tile_idx_in_head = 0;

        uint32_t tile_id = tile_row * head_dim_tiles;

        for (uint32_t col_tile = 0; col_tile < num_tile_cols; col_tile += block_size) {
            dfb_output.wait_front(block_size);
            uint32_t output_rd_offset = 0;
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                noc.async_write(
                    dfb_output, output_accessor, tile_bytes, {.offset_bytes = output_rd_offset}, {.page_id = tile_id});
                output_rd_offset += tile_bytes;
                tile_id++;
                tile_idx_in_head++;
                if (tile_idx_in_head == head_dim_tiles) {
                    tile_idx_in_head = 0;
                    head_idx++;
                    tile_id = head_idx * head_stride + tile_row * head_dim_tiles;
                }
            }
            noc.async_writes_flushed();
            dfb_output.pop_front(block_size);
        }
    }
    noc.async_write_barrier();
}
