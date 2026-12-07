// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "autograd/tensor.hpp"
#include "core/distributed/cp_backward_kernel.hpp"
#include "core/distributed/cp_sharding.hpp"
#include "metal/ops/ring_sdpa_bw/ring_sdpa_bw.hpp"
#include "metal/ops/ring_sdpa_fw/ring_sdpa_fw.hpp"

namespace ttml::ops::distributed {

/**
 * Ring Attention SDPA for Context Parallelism.
 *
 * Computes full-sequence attention when the sequence is sharded across CP devices.
 * Each device holds a chunk of Q, K, V and collaboratively computes attention over
 * the full sequence using ring communication.
 *
 * If CP is not enabled in ParallelismContext, falls back to regular SDPA.
 *
 * Algorithm, on each device:
 *   Step 0: causal SDPA over the local Q, K, V; its output and logsumexp seed O and L.
 *   For step in 1..cp_size-1:
 *     K, V = ring_shift(K, V, cp_axis)
 *     Attend to the part of K, V the mask lets this device see; merge into O, L (online softmax)
 *   Return O
 *
 * @param query Local query tensor (B, H, S_local, D)
 * @param key Local key tensor (B, G, S_local, D)
 * @param value Local value tensor (B, G, S_local, D)
 * @param mask Optional attention mask with shape (1, 1, S_local, S_full)
 *             where S_full = S_local * cp_size. Each device's mask contains
 *             attention values for its Q chunk attending to ALL K positions.
 *             Rolled per-device using ParallelismContext::get_cp_rank_tensor().
               TODO: Custom mask is not currently supported!!!
 * @param mask_type The type of mask to use. With Causal, step 0 is causal over the local K/V, and the later steps
 *             depend on the CP sharding (src = the device the K/V came from):
 *             - Contiguous: full attention if src < this device, nothing if src > this device.
 *             - ZigZag: Q chunk 1 x K/V chunk 0, plus Q chunk 0 x K/V chunk 0 if src < this device, else
 *               Q chunk 1 x K/V chunk 1, all unmasked: the same work on every device.
 * @param reuse_forward_kv Backward reads the forward's per-step K/V instead of ring-shifting them again.
 *             Unset: DistributedConfig::cp->reuse_forward_kv from the parallelism context (off by default).
 *             Costs 2 * (cp_size - 2) K-sized tensors per device, held until this node's backward has run.
 *             The memory-efficient runner holds them for one block at a time; the default runner holds every
 *             layer's.
 * The CP sharding is the ParallelismContext's (ContextParallelConfig::sharding), the same one RoPE and the token order
 * use. ZigZag requires mask_type Causal, S_local % 64 == 0, and tokens in zig-zag order.
 * @return Attention output tensor (B, H, S_local, D)
 *
 * Note: KV is passed in the ring (rather than Q) because in GQA, num_groups << num_heads,
 * making KV typically lighter to transfer.
 */
autograd::TensorPtr ring_attention_sdpa(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask = std::nullopt,
    const ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal,
    std::optional<bool> reuse_forward_kv = std::nullopt);

namespace detail {

// ring_attention_sdpa with the CP sharding given per call, for tests and benchmarks that run both shardings in one
// process. RoPE and the token order still follow the ParallelismContext, so the inputs must already be in this
// sharding's order. backward_kernel and cyclic_kv_partials unset: the ContextParallelConfig's.
autograd::TensorPtr ring_attention_sdpa(
    const autograd::TensorPtr& query,
    const autograd::TensorPtr& key,
    const autograd::TensorPtr& value,
    const std::optional<autograd::TensorPtr>& mask,
    ttml::metal::AttentionMaskType mask_type,
    std::optional<bool> reuse_forward_kv,
    core::distributed::CpSharding cp_sharding,
    std::optional<core::distributed::CpBackwardKernel> backward_kernel = std::nullopt,
    std::optional<uint32_t> cyclic_kv_partials = std::nullopt);

}  // namespace detail

}  // namespace ttml::ops::distributed
