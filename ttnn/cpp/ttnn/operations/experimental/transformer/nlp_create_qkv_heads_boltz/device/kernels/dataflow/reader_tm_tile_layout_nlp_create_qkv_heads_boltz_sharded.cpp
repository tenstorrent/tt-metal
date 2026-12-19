// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    Noc noc;

    uint32_t head_size = get_arg(args::head_size);
    uint32_t num_q_heads = get_arg(args::num_q_heads);
    uint32_t num_q_heads_per_core = get_arg(args::num_q_heads_per_core);
    uint32_t remote_q_head_start_idx = get_arg(args::remote_q_head_start_idx);
    uint32_t start_q_shard_id = get_arg(args::start_q_shard_id);
    uint32_t q_offset = get_arg(args::q_offset);

    // This core's Q output shard.
    const LocalTensorAccessor<uint32_t> q_out(tensor::q_out);

    // The input is width sharded and each shard holds whole heads: a head is read by its source shard id and its
    // byte offset in that shard.
    const auto q_tensor = TensorAccessor(tensor::input_q);
    const ShardView q_shards(q_tensor);

    uint32_t q_shard_id = start_q_shard_id;
    uint32_t remote_q_head_idx = remote_q_head_start_idx;
    uint32_t q_read_offset = remote_q_head_start_idx * head_size;
    uint32_t q_write_offset = q_offset;

    for (uint32_t q = 0; q < num_q_heads; ++q) {
        // Q
        noc.async_read(
            q_shards,
            q_out,
            head_size,
            {.shard_id = q_shard_id, .offset_bytes = q_read_offset},
            {.offset_bytes = q_write_offset});
        q_read_offset += head_size;
        q_write_offset += head_size;
        remote_q_head_idx++;
        if (remote_q_head_idx == num_q_heads_per_core) {
            remote_q_head_idx = 0;
            q_shard_id++;
            q_read_offset = 0;
        }
        noc.async_read_barrier();
    }

#ifdef READ_KV_HEADS
    // K/V heads are read only on the cores that also hold a K/V output shard (the leading cores of the Q grid, in
    // row-major order). The remaining Q cores are built without this block and without the K/V output binding.
    {
        uint32_t num_kv_heads = get_arg(args::num_kv_heads);
        uint32_t num_kv_heads_per_core = get_arg(args::num_kv_heads_per_core);
        uint32_t remote_kv_head_start_idx = get_arg(args::remote_kv_head_start_idx);
        uint32_t start_kv_shard_id = get_arg(args::start_kv_shard_id);
        uint32_t kv_section_offset = get_arg(args::kv_section_offset);  // byte offset of the K or V section in a shard

        // This core's K (reader instance) or V (writer instance) output shard.
        const LocalTensorAccessor<uint32_t> kv_out(tensor::kv_out);

#ifdef READ_FROM_INPUT_TENSOR_KV
        const auto kv_tensor = TensorAccessor(tensor::input_kv);
        const ShardView kv_shards(kv_tensor);
#else
        const auto& kv_shards = q_shards;  // fused QKV: the K/V sections live in the Q shards
#endif

        uint32_t kv_shard_id = start_kv_shard_id;
        uint32_t remote_kv_head_idx = remote_kv_head_start_idx;
        uint32_t kv_read_offset = kv_section_offset + remote_kv_head_start_idx * head_size;
        uint32_t kv_write_offset = 0;

        // K or V
        for (uint32_t kv = 0; kv < num_kv_heads; ++kv) {
            noc.async_read(
                kv_shards,
                kv_out,
                head_size,
                {.shard_id = kv_shard_id, .offset_bytes = kv_read_offset},
                {.offset_bytes = kv_write_offset});
            kv_read_offset += head_size;
            kv_write_offset += head_size;
            remote_kv_head_idx++;
            if (remote_kv_head_idx == num_kv_heads_per_core) {
                remote_kv_head_idx = 0;
                kv_shard_id++;
                kv_read_offset = kv_section_offset;
            }
            noc.async_read_barrier();
        }
    }
#endif
}
