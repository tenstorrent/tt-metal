// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t weight_addr = get_arg_val<uint32_t>(0);
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(2);

    if (num_col_tiles == 0) {
        return;
    }

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t cache_col_in_l1 = get_compile_time_arg_val(2);

    constexpr auto weight_accessor_args = TensorAccessorArgs<3>();
    const auto weight_accessor = TensorAccessor(weight_accessor_args, weight_addr);

    constexpr uint32_t cb_weight_in = 0;
    const uint32_t tile_bytes = get_local_cb_interface(cb_weight_in).fifo_page_size;
    Noc noc;
    DataflowBuffer weight_in_cb(cb_weight_in);

    for (uint32_t col_idx = 0; col_idx < num_col_tiles; ++col_idx) {
        const uint32_t flat_col = col_start + col_idx;
        const uint32_t batch = flat_col / n_tiles;
        const uint32_t col = flat_col % n_tiles;
        const uint32_t base_page = batch * k_tiles * n_tiles + col;

        if constexpr (cache_col_in_l1 != 0) {
            weight_in_cb.reserve_back(k_tiles);
            for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                noc.async_read(
                    weight_accessor,
                    weight_in_cb,
                    tile_bytes,
                    {.page_id = base_page + k_tile * n_tiles},
                    {.offset_bytes = k_tile * tile_bytes});
            }
            noc.async_read_barrier();
            weight_in_cb.push_back(k_tiles);
        } else {
            // Pass 1 (per-column max) + Pass 2 (slicing)
            for (uint32_t pass = 0; pass < 2; ++pass) {
                for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
                    weight_in_cb.reserve_back(1);
                    noc.async_read(
                        weight_accessor,
                        weight_in_cb,
                        tile_bytes,
                        {.page_id = base_page + k_tile * n_tiles},
                        {.offset_bytes = 0});
                    noc.async_read_barrier();
                    weight_in_cb.push_back(1);
                }
            }
        }
    }
}
