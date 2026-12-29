// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/local_tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    auto num_tile_rows = get_arg(args::num_tile_rows);
    auto num_tile_cols = get_arg(args::num_tile_cols);
    auto shard_width_tiles = get_arg(args::shard_width_tiles);

    Noc noc;
    DataflowBuffer src_dfb(dfb::src);
    // The resident shard is this core's L1: walk it as a loopback NoC endpoint (same transfers as the legacy kernel).
    const LocalTensorAccessor<uint32_t> s(tensor::input);

    const uint32_t tile_size = src_dfb.get_tile_size();

    // Reads the first num_tile_cols tiles of each of the shard's first num_tile_rows tile rows.
    for (uint32_t r = 0; r < num_tile_rows; ++r) {
        uint32_t local_l1_read_offset = r * shard_width_tiles * tile_size;
        for (uint32_t c = 0; c < num_tile_cols; ++c) {
            src_dfb.reserve_back(1);
            noc.async_read(s, src_dfb, tile_size, {.offset_bytes = local_l1_read_offset}, {.offset_bytes = 0});
            noc.async_read_barrier();

            src_dfb.push_back(1);
            local_l1_read_offset += tile_size;
        }
    }
}
