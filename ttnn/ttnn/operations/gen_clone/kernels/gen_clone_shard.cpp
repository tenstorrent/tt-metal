// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_clone local-shard kernel (regime `local_shard`): input and output carry the same shard spec, so
// every core's output shard is the clone of the input shard already resident in its own L1. Nothing
// crosses the NoC to another core and no TensorAccessor addresses the shard (native sharding).
//
// CT arg 0 selects the mode:
//  - SHARD_COPY (same dtype): one self-aimed NoC read moves bytes [offset, offset + bytes) of the
//    input shard onto the same range of the output shard. The descriptor runs this kernel on both data
//    movement RISCs, each on its own NoC and its own half of the shard. Common RT args: input shard
//    address, output shard address, offset, bytes (both addresses are the same on every core).
//  - SHARD_PUSH (dtype conversion): the input CB is backed on the input shard; publish its CT-arg-2
//    pages to the compute kernel, which converts them straight into the CB backed on the output shard.
//
// Raw dataflow: there is no kernel_lib helper for "whole shard, one transfer"; local_copy_helpers'
// stateful reads are single-packet only, and a shard is one multi-packet span.

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t SHARD_COPY = 0;
constexpr uint32_t SHARD_PUSH = 1;
}  // namespace

void kernel_main() {
    constexpr uint32_t mode = get_compile_time_arg_val(0);
    static_assert(mode == SHARD_COPY || mode == SHARD_PUSH, "gen_clone: unknown shard mode");
    if constexpr (mode == SHARD_COPY) {
        const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
        const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
        const uint32_t offset = get_common_arg_val<uint32_t>(2);
        const uint32_t bytes = get_common_arg_val<uint32_t>(3);
        if (bytes != 0) {
            noc_async_read(get_noc_addr(in_addr + offset), out_addr + offset, bytes);
            noc_async_read_barrier();
        }
    } else {
        constexpr uint32_t cb_shard_in = get_compile_time_arg_val(1);
        constexpr uint32_t shard_pages = get_compile_time_arg_val(2);
        cb_reserve_back(cb_shard_in, shard_pages);
        cb_push_back(cb_shard_in, shard_pages);
    }
}
