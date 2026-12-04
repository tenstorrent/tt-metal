// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Reader (NCRISC, NoC0) of regime `tile_untilize`: for each unit, reads its block_tile_cols tiles (whole
// pages, any input placement through the TensorAccessor) into one cb_tiles slot and pushes the block.

#include "api/dataflow/dataflow_api.h"
#include "g6_untilize_tiles.hpp"

void kernel_main() {
    using T = g6_untilize::TileArgs;
    constexpr auto input_args = TensorAccessorArgs<T::next_ct_arg>();
    const auto input = TensorAccessor(input_args, get_common_arg_val<uint32_t>(0));
    const uint32_t tile_bytes = get_tile_size(T::cb_tiles);

    const uint32_t unit0 = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    for (uint32_t u = unit0; u < unit0 + num_units; ++u) {
        const g6_untilize::Unit unit = g6_untilize::unit_of(u);
        uint32_t page = (unit.image * T::tile_rows_per_image + unit.tile_row) * T::tensor_tile_cols +
                        unit.col_block * T::block_tile_cols;
        cb_reserve_back(T::cb_tiles, T::block_tile_cols);
        uint32_t l1 = get_write_ptr(T::cb_tiles);
        for (uint32_t j = 0; j < T::block_tile_cols; ++j) {
            noc_async_read(input.get_noc_addr(page), l1, tile_bytes);
            ++page;
            l1 += tile_bytes;
        }
        noc_async_read_barrier();
        cb_push_back(T::cb_tiles, T::block_tile_cols);
    }
}
