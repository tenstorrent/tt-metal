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
#include "api/debug/dprint.h"
#include "api/debug/dprint_pages.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t output_tiles_per_row = get_arg(args::output_tiles_per_row);

    const uint32_t tile_row_start = get_arg(args::tile_row_start);
    const uint32_t tile_row_end = get_arg(args::tile_row_end);

    const auto output_accessor = TensorAccessor(tensor::output);

    Noc noc;
    DataflowBuffer dfb_output(dfb::output);

    const uint32_t tile_bytes = dfb_output.get_tile_size();

    for (uint32_t tile_row = tile_row_start; tile_row < tile_row_end; tile_row++) {
        uint32_t tile_id = tile_row * output_tiles_per_row;
        dfb_output.wait_front(output_tiles_per_row);
        uint32_t output_rd_offset = 0;
        for (uint32_t tile_col = 0; tile_col < output_tiles_per_row; tile_col++) {
            noc.async_write(
                dfb_output, output_accessor, tile_bytes, {.offset_bytes = output_rd_offset}, {.page_id = tile_id});
            tile_id++;
            output_rd_offset += tile_bytes;
        }
        noc.async_writes_flushed();
        dfb_output.pop_front(output_tiles_per_row);
    }
    noc.async_write_barrier();
}
