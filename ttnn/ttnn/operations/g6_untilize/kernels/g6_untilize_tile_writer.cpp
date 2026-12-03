// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Writer (BRISC, NoC1) of regime `tile_untilize`: for each unit, waits for its untilized block (tile_h rows
// of block_tile_cols * tile_w elements), stores the valid rows and columns, and pops the block.

#include "api/dataflow/dataflow_api.h"
#include "g6_untilize_tiles.hpp"
#include "g6_untilize_store.hpp"

void kernel_main() {
    using T = g6_untilize::TileArgs;
    using S = g6_untilize::StoreArgs<T::next_ct_arg>;
    constexpr auto output_args = TensorAccessorArgs<S::next_ct_arg>();
    constexpr uint32_t block_elems = T::block_tile_cols * T::tile_w;
    constexpr uint32_t row_stride_bytes = block_elems * S::elem_bytes;
    static_assert(S::rows_per_image == T::rows_per_image, "store and unit geometry share the logical height");
    const auto output = TensorAccessor(output_args, get_common_arg_val<uint32_t>(0));

    const uint32_t unit0 = get_arg_val<uint32_t>(0);
    const uint32_t num_units = get_arg_val<uint32_t>(1);
    for (uint32_t u = unit0; u < unit0 + num_units; ++u) {
        const g6_untilize::Unit unit = g6_untilize::unit_of(u);
        const uint32_t h0 = unit.tile_row * T::tile_h;
        const uint32_t rows = (T::rows_per_image - h0 < T::tile_h) ? T::rows_per_image - h0 : T::tile_h;
        const uint32_t col0 = unit.col_block * block_elems;
        const uint32_t cols = (T::row_elems - col0 < block_elems) ? T::row_elems - col0 : block_elems;
        cb_wait_front(T::cb_rows, T::block_tile_cols);
        g6_untilize::store_row_block<S>(
            output, get_read_ptr(T::cb_rows), row_stride_bytes, unit.image * T::rows_per_image + h0, rows, col0, cols);
        cb_pop_front(T::cb_rows, T::block_tile_cols);
    }
}
