// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_tilize_with_zero_padding — regime R-shard (Refinement 3): native zero-copy sharding.
// Input and output share one tile-aligned L1 shard spec, so each core's input shard (sh rows x sw
// elements, row-major) is exactly the tilize helper's input for sh/32 blocks of sw/32 tiles, and its
// output shard is the tiles of the same region. Both CBs are backed on the shards: no NoC traffic.
// This one dataflow kernel plays both sides of the compute kernel's tilize:
//   is_producer = 1 (reader role): announce the resident input shard pages to compute.
//   is_producer = 0 (writer role): wait until compute has packed every output tile into the shard.
// Its own file rather than a branch of the R-grid reader/writer: those kernels' whole job is NoC
// transfer through TensorAccessor, of which this regime has none.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_tilize_with_zero_padding_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t num_pages = get_compile_time_arg_val(1);
    constexpr uint32_t is_producer = get_compile_time_arg_val(2);

    if constexpr (is_producer) {
        MaybeDeviceZoneScope("shard_announce");
        cb_reserve_back(cb_id, num_pages);
        cb_push_back(cb_id, num_pages);
    } else {
        MaybeDeviceZoneScope("shard_wait_compute");
        cb_wait_front(cb_id, num_pages);
        cb_pop_front(cb_id, num_pages);
    }
}
