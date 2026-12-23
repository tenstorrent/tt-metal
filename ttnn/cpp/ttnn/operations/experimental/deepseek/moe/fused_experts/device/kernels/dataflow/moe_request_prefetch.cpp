// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

// persistent_moe_request's prefetch: while the request is out, this core copies its shard of each DRAM source into the
// shard it holds of the paired L1 tensor (see PersistentMoeRequestInputs).
//
// Compile-time args: 0: num_pairs, then per pair its shard's bytes; then each source's TensorAccessorArgs
// Runtime args: per pair {the source shard (kNoShard: none for this core), source address, destination L1 address}
constexpr uint32_t kNoShard = 0xFFFFFFFFu;
constexpr uint32_t num_pairs = get_compile_time_arg_val(0);

template <uint32_t pair, uint32_t accessor_offset>
FORCE_INLINE void prefetch() {
    if constexpr (pair < num_pairs) {
        constexpr auto src_args = TensorAccessorArgs<accessor_offset>();
        const uint32_t shard = get_arg_val<uint32_t>(3 * pair);
        if (shard != kNoShard) {
            const auto src = TensorAccessor(src_args, get_arg_val<uint32_t>(3 * pair + 1));
            noc_async_read(
                src.get_shard_noc_addr(shard), get_arg_val<uint32_t>(3 * pair + 2), get_compile_time_arg_val(1 + pair));
        }
        prefetch<pair + 1, src_args.next_compile_time_args_offset()>();
    }
}

void kernel_main() {
    DeviceZoneScopedN("MOE_REQ_PREFETCH");
    prefetch<0, 1 + num_pairs>();
    noc_async_read_barrier();
}
