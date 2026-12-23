// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "experimental/kernel_args.h"

#include "argmax_nc_common.hpp"

/**
 * Reader kernel for register-based argmax over any dim but the last of a ROW_MAJOR input.
 *
 * The input is read as it is stored, with no tilize in front: the tilize compute path would take
 * bfloat16 through SrcA and turn every NaN into an infinity. For each output tile this kernel pushes
 * `reduce_size` tiles into dfb::in0, one per index of the reduced dim, each holding the elements
 * argmax_nc_row_major_tile() assigns to it, in the input's own element format.
 * Unused tile elements are left as they are; the writer does not write them out.
 */
void kernel_main() {
    constexpr uint32_t width = get_arg(args::width);
    constexpr uint32_t inner_rows = get_arg(args::inner_rows);
    constexpr uint32_t reduce_size = get_arg(args::reduce_size);
    constexpr uint32_t rows_per_tile = get_arg(args::rows_per_tile);
    constexpr uint32_t segments_per_row = get_arg(args::segments_per_row);
    constexpr uint32_t tiles_per_slab = get_arg(args::tiles_per_slab);
    constexpr uint32_t row_stride_elems = get_arg(args::row_stride_elems);
    constexpr uint32_t src_element_bytes = get_arg(args::src_element_bytes);
    constexpr uint32_t row_stride_bytes = row_stride_elems * src_element_bytes;

    const uint32_t num_output_tiles = get_arg(args::num_output_tiles);
    const uint32_t start_id = get_arg(args::start_id);

    constexpr uint32_t onetile = 1;

    const auto s0 = TensorAccessor(tensor::input);

    const Noc noc;
    DataflowBuffer dfb(dfb::in0);

    for (uint32_t out_i = 0; out_i < num_output_tiles; ++out_i) {
        const uint32_t output_tile_id = start_id + out_i;
        const uint32_t outer_index = output_tile_id / tiles_per_slab;
        const ArgmaxNcRowMajorTile tile = argmax_nc_row_major_tile(
            output_tile_id % tiles_per_slab, width, inner_rows, rows_per_tile, segments_per_row);
        const uint32_t row_bytes = tile.elems_per_row * src_element_bytes;
        const uint32_t offset_bytes = tile.offset_in_row * src_element_bytes;

        // Input pages are rows: slab k of this outer index starts at page (outer_index * reduce_size + k) * inner_rows.
        uint32_t page_id = (outer_index * reduce_size * inner_rows) + tile.first_row;

        for (uint32_t k = 0; k < reduce_size; ++k) {
            dfb.reserve_back(onetile);
            const uint32_t l1_write_addr = dfb.get_write_ptr();
            for (uint32_t row = 0; row < tile.num_rows; ++row) {
                CoreLocalMem<uint32_t> dst(l1_write_addr + (row * row_stride_bytes));
                noc.async_read(
                    s0, dst, row_bytes, {.page_id = page_id + row, .offset_bytes = offset_bytes}, {.offset_bytes = 0});
            }
            noc.async_read_barrier();
            dfb.push_back(onetile);

            page_id += inner_rows;
        }
    }
}
