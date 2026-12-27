// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t width_tiles = get_arg(args::width_tiles);

    const uint32_t start_height_tile = get_arg(args::start_height_tile);
    const uint32_t end_height_tile = get_arg(args::end_height_tile);

    // Get scores and bias tensor accessors
    const auto scores_accessor = TensorAccessor(tensor::scores);
    const auto bias_accessor = TensorAccessor(tensor::bias);

    Noc noc;
    DataflowBuffer cb_in_scores(dfb::in_scores);
    DataflowBuffer cb_in_bias(dfb::in_bias);
    const uint32_t scores_tile_bytes = cb_in_scores.get_tile_size();
    const uint32_t bias_tile_bytes = cb_in_bias.get_tile_size();

    for (uint32_t height_tile = start_height_tile; height_tile < end_height_tile; height_tile++) {
        uint32_t base_page = height_tile * width_tiles;
        for (uint32_t width_tile = 0; width_tile < width_tiles; width_tile++) {
            uint32_t page = base_page + width_tile;
            cb_in_scores.reserve_back(1);
            cb_in_bias.reserve_back(1);
            noc.async_read(scores_accessor, cb_in_scores, scores_tile_bytes, {.page_id = page}, {.offset_bytes = 0});
            noc.async_read(bias_accessor, cb_in_bias, bias_tile_bytes, {.page_id = page}, {.offset_bytes = 0});
            noc.async_read_barrier();
            cb_in_scores.push_back(1);
            cb_in_bias.push_back(1);
        }
    }
}
