// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// all_reduce_async one_shot: link sender (local NoC) side. See create_one_shot_descriptor in the program factory.
//   1. Stage the input tiles of every remote-owned chunk of this link in the RS CB, in the writer's send order, a batch
//      of chunks per read barrier.
//   2. Wait until every owner core of this link has reduced its chunk (ag_ready semaphore), then stage those reduced
//      chunks (the owners' output shards) in the AG CB for the writer's multicast.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/tensor/tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include <algorithm>
#include <cstdint>

constexpr uint32_t cb_rs_id = get_compile_time_arg_val(0);
constexpr uint32_t cb_ag_id = get_compile_time_arg_val(1);
constexpr uint32_t in_page_size = get_compile_time_arg_val(2);
constexpr uint32_t out_page_size = get_compile_time_arg_val(3);
constexpr uint32_t chunk_tiles = get_compile_time_arg_val(4);
constexpr uint32_t batch_chunks = get_compile_time_arg_val(5);
constexpr uint32_t ag_ready_sem_id = get_compile_time_arg_val(6);
constexpr auto in_args = TensorAccessorArgs<7>();
constexpr auto out_args = TensorAccessorArgs<in_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t in_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    size_t arg_idx = 0;
    const uint32_t num_rs_chunks = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_ag_chunks = get_arg_val<uint32_t>(arg_idx++);

    Noc noc;
    CircularBuffer cb_rs(cb_rs_id);
    CircularBuffer cb_ag(cb_ag_id);
    Semaphore<> ag_ready(ag_ready_sem_id);
    const auto in_tensor = TensorAccessor(in_args, in_addr);
    const auto out_tensor = TensorAccessor(out_args, out_addr);
    const ShardView in_shards(in_tensor);
    const ShardView out_shards(out_tensor);

    // 1. Remote-owned chunks: per chunk, num_segs then (input shard id, first tile in that input shard, tiles).
    for (uint32_t done = 0; done < num_rs_chunks;) {
        const uint32_t n = std::min(batch_chunks, num_rs_chunks - done);
        cb_rs.reserve_back(n * chunk_tiles);
        uint32_t dst_offset = 0;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t num_segs = get_arg_val<uint32_t>(arg_idx++);
            for (uint32_t s = 0; s < num_segs; s++) {
                const uint32_t shard_id = get_arg_val<uint32_t>(arg_idx++);
                const uint32_t first_tile = get_arg_val<uint32_t>(arg_idx++);
                const uint32_t tiles = get_arg_val<uint32_t>(arg_idx++);
                noc.async_read(
                    in_shards,
                    cb_rs,
                    tiles * in_page_size,
                    {.shard_id = shard_id, .offset_bytes = first_tile * in_page_size},
                    {.offset_bytes = dst_offset});
                dst_offset += tiles * in_page_size;
            }
        }
        noc.async_read_barrier();
        cb_rs.push_back(n * chunk_tiles);
        done += n;
    }

    // 2. This device's reduced chunks of this link, once their owner cores are done. Each chunk is one whole
    // output shard, named by its shard id.
    if (num_ag_chunks > 0) {
        ag_ready.wait(num_ag_chunks);
        cb_ag.reserve_back(num_ag_chunks * chunk_tiles);
        uint32_t dst_offset = 0;
        for (uint32_t j = 0; j < num_ag_chunks; j++) {
            const uint32_t shard_id = get_arg_val<uint32_t>(arg_idx++);
            noc.async_read(
                out_shards, cb_ag, chunk_tiles * out_page_size, {.shard_id = shard_id}, {.offset_bytes = dst_offset});
            dst_offset += chunk_tiles * out_page_size;
        }
        noc.async_read_barrier();
        cb_ag.push_back(num_ag_chunks * chunk_tiles);
    }
}
