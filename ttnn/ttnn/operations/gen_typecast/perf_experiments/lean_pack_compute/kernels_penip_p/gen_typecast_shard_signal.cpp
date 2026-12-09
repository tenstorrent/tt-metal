// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_typecast native-shard handshake — regime R7 `shard_resident` (Refinement 6).
// Input and output shards are resident in this core's L1 and back cb_input_tiles / cb_output_tiles directly
// (cb_descriptor_from_sharded_tensor: zero copy, no NoC traffic). The dataflow side only publishes the resident input
// shard to compute (one reserve / push of the whole shard: the shard IS the block) and waits for compute to finish
// packing the output shard in place (one wait). mode 0 = input publisher (NCRISC), mode 1 = output sink (BRISC).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t mode = get_compile_time_arg_val(1);
    const uint32_t shard_tiles = get_arg_val<uint32_t>(0);
    if constexpr (mode == 0) {
        cb_reserve_back(cb_id, shard_tiles);
        cb_push_back(cb_id, shard_tiles);
    } else {
        cb_wait_front(cb_id, shard_tiles);
    }
}
