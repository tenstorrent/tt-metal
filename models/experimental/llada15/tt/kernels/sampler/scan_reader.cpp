// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This core's tiles of one tile row of logits, in batches of half the circular buffer.
//
// Compile-time args: 0 BATCH, 1.. accessor of the logits. Common runtime args: 0 logits address.
// Runtime args: 0 first page, 1 tiles.

#include "api/dataflow/dataflow_api.h"
#include "stats.hpp"

void kernel_main() {
    using namespace sampler;
    constexpr uint32_t BATCH = get_compile_time_arg_val(0);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto logits = TensorAccessor(args, get_common_arg_val<uint32_t>(0));
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t tiles = get_arg_val<uint32_t>(1);

    for (uint32_t i = 0; i < tiles; i += BATCH) {
        const uint32_t n = tiles - i < BATCH ? tiles - i : BATCH;
        cb_reserve_back(CB_LOGITS, n);
        const uint32_t l1 = get_write_ptr(CB_LOGITS);
        for (uint32_t j = 0; j < n; ++j) {
            noc_async_read(logits.get_noc_addr(first + i + j), l1 + j * TILE_BYTES, TILE_BYTES);
        }
        noc_async_read_barrier();
        cb_push_back(CB_LOGITS, n);
    }
}
