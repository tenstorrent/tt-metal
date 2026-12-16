// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    Noc noc;

    constexpr uint32_t width_tiles = get_arg(args::width_tiles);

    DataflowBuffer cb_scores(dfb::in_scores);
    DataflowBuffer cb_bias(dfb::in_bias);

    const uint32_t start_height_tile = get_arg(args::start_height_tile);
    const uint32_t end_height_tile = get_arg(args::end_height_tile);

    // Get scores and bias tensor accessors
    const auto scores_accessor = TensorAccessor(tensor::scores);
    const auto bias_accessor = TensorAccessor(tensor::bias);

    const uint32_t scores_tile_bytes = cb_scores.get_tile_size();
    const uint32_t bias_tile_bytes = cb_bias.get_tile_size();

    for (uint32_t height_tile = start_height_tile; height_tile < end_height_tile; height_tile++) {
        uint32_t base_page = height_tile * width_tiles;
        for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
            uint32_t page = base_page + width_tile;
            cb_scores.reserve_back(1);
            cb_bias.reserve_back(1);
            noc.async_read(
                scores_accessor,
                CoreLocalMem<uint32_t>(cb_scores.get_write_ptr()),
                scores_tile_bytes,
                {.page_id = page},
                {});
            noc.async_read(
                bias_accessor, CoreLocalMem<uint32_t>(cb_bias.get_write_ptr()), bias_tile_bytes, {.page_id = page}, {});
            noc.async_read_barrier();
            cb_scores.push_back(1);
            cb_bias.push_back(1);
        }
    }
}
