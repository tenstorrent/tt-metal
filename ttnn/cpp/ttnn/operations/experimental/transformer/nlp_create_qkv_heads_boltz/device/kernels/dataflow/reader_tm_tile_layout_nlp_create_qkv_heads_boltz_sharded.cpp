// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    Noc noc;

    uint32_t head_size = get_arg_val<uint32_t>(0);
    uint32_t num_q_heads = get_arg_val<uint32_t>(1);
    uint32_t num_q_heads_per_core = get_arg_val<uint32_t>(2);
    uint32_t remote_q_head_start_idx = get_arg_val<uint32_t>(3);
    uint32_t start_q_shard_id = get_arg_val<uint32_t>(4);
    uint32_t q_addr = get_arg_val<uint32_t>(5);
    uint32_t q_offset = get_arg_val<uint32_t>(6);
    constexpr uint32_t cb_id_q_out = get_compile_time_arg_val(0);
    constexpr auto q_args = TensorAccessorArgs<2>();
    constexpr auto kv_args = TensorAccessorArgs<q_args.next_compile_time_args_offset()>();

    bool read_kv_heads = get_arg_val<uint32_t>(7);

    CircularBuffer cb_q_out(cb_id_q_out);

    // The input is width sharded and each shard holds whole heads: a head is read by its source shard id and its
    // byte offset in that shard.
    const auto q_tensor = TensorAccessor(q_args, q_addr);
    const ShardView q_shards(q_tensor);

    uint32_t q_shard_id = start_q_shard_id;
    uint32_t remote_q_head_idx = remote_q_head_start_idx;
    uint32_t q_read_offset = remote_q_head_start_idx * head_size;
    uint32_t q_write_addr = cb_q_out.get_write_ptr() + q_offset;

    for (uint32_t q = 0; q < num_q_heads; ++q) {
        // Q
        noc.async_read(
            q_shards,
            CoreLocalMem<uint32_t>(q_write_addr),
            head_size,
            {.shard_id = q_shard_id, .offset_bytes = q_read_offset},
            {});
        q_read_offset += head_size;
        q_write_addr += head_size;
        remote_q_head_idx++;
        if (remote_q_head_idx == num_q_heads_per_core) {
            remote_q_head_idx = 0;
            q_shard_id++;
            q_read_offset = 0;
        }
        noc.async_read_barrier();
    }

    if (read_kv_heads) {
        uint32_t num_kv_heads = get_arg_val<uint32_t>(8);
        uint32_t num_kv_heads_per_core = get_arg_val<uint32_t>(9);
        uint32_t remote_kv_head_start_idx = get_arg_val<uint32_t>(10);
        uint32_t start_kv_shard_id = get_arg_val<uint32_t>(11);
        uint32_t kv_addr = get_arg_val<uint32_t>(12);
        uint32_t kv_section_offset = get_arg_val<uint32_t>(13);  // byte offset of the K or V section in a shard
        uint32_t num_kv_tiles = get_arg_val<uint32_t>(14);
        constexpr uint32_t cb_id_kv_out = get_compile_time_arg_val(1);

        CircularBuffer cb_kv_out(cb_id_kv_out);

        const auto kv_tensor = TensorAccessor(kv_args, kv_addr);
        const ShardView kv_shards(kv_tensor);

        uint32_t kv_shard_id = start_kv_shard_id;
        uint32_t remote_kv_head_idx = remote_kv_head_start_idx;
        uint32_t kv_read_offset = kv_section_offset + remote_kv_head_start_idx * head_size;
        cb_kv_out.reserve_back(num_kv_tiles);
        uint32_t kv_write_addr = cb_kv_out.get_write_ptr();

        // K or V
        for (uint32_t kv = 0; kv < num_kv_heads; ++kv) {
            noc.async_read(
                kv_shards,
                CoreLocalMem<uint32_t>(kv_write_addr),
                head_size,
                {.shard_id = kv_shard_id, .offset_bytes = kv_read_offset},
                {});
            kv_read_offset += head_size;
            kv_write_addr += head_size;
            remote_kv_head_idx++;
            if (remote_kv_head_idx == num_kv_heads_per_core) {
                remote_kv_head_idx = 0;
                kv_shard_id++;
                kv_read_offset = kv_section_offset;
            }
            noc.async_read_barrier();
        }
        cb_kv_out.push_back(num_kv_tiles);
    }
}
