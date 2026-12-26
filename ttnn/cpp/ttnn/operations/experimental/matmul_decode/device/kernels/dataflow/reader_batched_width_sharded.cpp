// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// Gathers this core's batch-block rows of width(K)-sharded A into full_in0 (sender-major layout).
void kernel_main() {
    constexpr uint32_t block_slice_tiles = get_arg(args::block_slice_tiles);
    constexpr uint32_t tile_size_bytes = get_arg(args::tile_size_bytes);
    constexpr uint32_t num_senders = get_arg(args::num_senders);
    constexpr uint32_t in1_num_tiles = get_arg(args::in1_num_tiles);

    const uint32_t b_idx = get_arg(args::b_idx);

    const uint32_t block_slice_bytes = block_slice_tiles * tile_size_bytes;

    Noc noc;
    DataflowBuffer in1(dfb::in1);
    DataflowBuffer full_in0(dfb::full_in0);
    const auto in0 = TensorAccessor(tensor::in0);
    const ShardView in0_shards(in0);

    in1.reserve_back(in1_num_tiles);
    in1.push_back(in1_num_tiles);
    full_in0.reserve_back(num_senders * block_slice_tiles);

    const uint32_t src_offset_bytes = b_idx * block_slice_bytes;
    for (uint32_t s = 0; s < num_senders; ++s) {
        noc.async_read(
            in0_shards,
            full_in0,
            block_slice_bytes,
            {.shard_id = s, .offset_bytes = src_offset_bytes},
            {.offset_bytes = s * block_slice_bytes});
    }
    noc.async_read_barrier();

    full_in0.push_back(num_senders * block_slice_tiles);
}
