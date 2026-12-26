// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Writer kernel for register-based argmax over any dim but the last of a ROW_MAJOR input.
// Each UINT32 tile from the compute kernel holds the indices for the elements
// argmax_nc_row_major_tile() assigns to it; they are written straight to the rows (pages) of the
// ROW_MAJOR output, with no untilize after.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

#include "argmax_nc_common.hpp"

void kernel_main() {
    constexpr uint32_t width = get_arg(args::width);
    constexpr uint32_t inner_rows = get_arg(args::inner_rows);
    constexpr uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    constexpr uint32_t segments_per_row = get_arg(args::segments_per_row);
    constexpr uint32_t tiles_per_slab = get_arg(args::tiles_per_slab);
    constexpr uint32_t row_stride_bytes = get_arg(args::row_stride_elems) * sizeof(uint32_t);

    const uint32_t num_output_tiles = get_arg(args::num_output_tiles);
    const uint32_t start_id = get_arg(args::start_id);

    constexpr uint32_t onetile = 1;

    const auto s0 = TensorAccessor(tensor::output);

    const Noc noc;
    DataflowBuffer dfb(dfb::out0);

    for (uint32_t out_i = 0; out_i < num_output_tiles; ++out_i) {
        const uint32_t output_tile_id = start_id + out_i;
        const uint32_t outer_index = output_tile_id / tiles_per_slab;
        const ArgmaxNcRowMajorTile tile = argmax_nc_row_major_tile(
            output_tile_id % tiles_per_slab, width, inner_rows, rows_per_tile, segments_per_row);
        const uint32_t row_bytes = tile.elems_per_row * sizeof(uint32_t);
        const uint32_t offset_bytes = tile.offset_in_row * sizeof(uint32_t);

        // Output pages are rows: the reduced dim is gone, so an outer index owns inner_rows of them.
        const uint32_t page_id = (outer_index * inner_rows) + tile.first_row;

        dfb.wait_front(onetile);
        const uint32_t l1_read_addr = dfb.get_read_ptr();
        for (uint32_t row = 0; row < tile.num_rows; ++row) {
            CoreLocalMem<uint32_t> src(l1_read_addr + (row * row_stride_bytes));
            noc.async_write(
                src, s0, row_bytes, {.offset_bytes = 0}, {.page_id = page_id + row, .offset_bytes = offset_bytes});
        }
        noc.async_write_barrier();
        dfb.pop_front(onetile);
    }
}
