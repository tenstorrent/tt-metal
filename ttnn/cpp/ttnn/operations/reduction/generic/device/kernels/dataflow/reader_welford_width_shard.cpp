// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/reduction/generic/device/kernels/welford_width_partition.hpp"

void kernel_main() {
    constexpr ttnn::prim::WelfordWidthPartition partition{get_arg(args::max_tiles), get_arg(args::short_shards)};
    const auto tiles = partition.tile_range(get_arg(args::shard)).count;
    constexpr uint32_t read_block_tiles = 8;
    const auto src = TensorAccessor(tensor::src);
    const Noc noc;
    DataflowBuffer in(dfb::in);
    const auto bytes = in.get_tile_size();
    // Every shard uses the first column of the same tile as its per-row origin.
    in.reserve_back(1);
    noc.async_read(src, in, bytes, {.page_id = get_arg(args::row_start)}, {});
    noc.async_read_barrier();
    in.push_back(1);
    for (uint32_t i = 0; i < tiles;) {
        const auto n = std::min<uint32_t>(read_block_tiles, tiles - i);
        in.reserve_back(n);
        for (uint32_t j = 0; j < n; ++j) {
            noc.async_read(
                src, in, bytes, {.page_id = get_arg(args::shard_start) + i + j}, {.offset_bytes = j * bytes});
        }
        noc.async_read_barrier();
        in.push_back(n);
        i += n;
    }
}
