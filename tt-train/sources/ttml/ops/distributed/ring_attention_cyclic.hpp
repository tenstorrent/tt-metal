// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "core/distributed/cp_sharding.hpp"
#include "metal/common/const_utils.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttml::ops::distributed {

// The block height the cyclic backward runs a ring step at, and what it buys.
struct CyclicBlockPlan {
    uint32_t rows_per_block_tiles = 0U;  // Bt: 1, 2 or 4
    uint32_t cores_per_group = 0U;       // C = chunk rows / (2 * Bt * 32)
    uint32_t groups = 0U;                // side by side, after the key-head cap
    uint32_t cores = 0U;                 // groups * C
    uint32_t kv_partials = 1U;           // dK / dV partials per key head the plan was made for
};

// Picks the block height for the cyclic backward on this query's local sequence (half of it under zig-zag).
//
// Taller blocks run faster per core, but a key head's query heads run one after another on one group, so a launch
// has at most batch * key heads groups of C cores, and C shrinks as Bt grows. With few key heads per chip (Llama 8B
// at TP4 has 2) the tallest block can leave most of the grid idle. The planner scores each height by
// cores used * measured per-core rate and takes the best; `requested` != 0 forces a height.
// Logs its choice once per distinct shape.
//
// kv_partials splits each key head's query heads into that many subgroups with their own dK / dV partial, which
// raises the cap to batch * key heads * kv_partials groups (see CyclicSDPABackwardParams::kv_partials).
CyclicBlockPlan plan_cyclic_backward_blocks(
    const ttnn::Tensor& query,
    const ttnn::Tensor& key,
    core::distributed::CpSharding sharding,
    uint32_t requested = 0U,
    uint32_t kv_partials = 1U);

// Everything the cyclic ring backward reads. Tensors are whole local sequences: under zig-zag, chunk 0 then chunk 1.
struct CyclicRingBackwardArgs {
    ttnn::Tensor query;
    ttnn::Tensor key;  // the device's own K/V: step 0
    ttnn::Tensor value;
    ttnn::Tensor attn_output;
    ttnn::Tensor grad_output;
    ttnn::Tensor lse;  // (B, H, S, 1) or (B, H, S, 32) FP32, the global logsumexp
    // K/V at the last ring step (ring_size - 1), shifted back step by step; or, when non-empty, the forward's K/V
    // of every step (k_steps[s] for s >= 1), read without shifting.
    ttnn::Tensor k_last;
    ttnn::Tensor v_last;
    std::vector<ttnn::Tensor> k_steps;
    std::vector<ttnn::Tensor> v_steps;
    uint32_t ring_size = 0U;
    uint32_t cp_axis = 0U;
    ttml::metal::AttentionMaskType mask_type = ttml::metal::AttentionMaskType::Causal;
    core::distributed::CpSharding sharding = core::distributed::CpSharding::Contiguous;
    uint32_t rows_per_block_tiles = 0U;  // 0: plan_cyclic_backward_blocks
    // dK / dV partials per key head. The accumulators then carry kv_partials times the key's heads around the ring
    // and are summed once, after the last step. Must divide the query heads per key head.
    uint32_t kv_partials = 1U;
};

struct CyclicRingGrads {
    ttnn::Tensor query;  // FP32
    ttnn::Tensor key;
    ttnn::Tensor value;
};

// The ring backward on ring_cyclic_sdpa_bw: one fused launch per step (two at step 0 under zig-zag: the full block,
// then the two triangles), each adding into the FP32 dQ / dK / dV accumulators on device. No per-step zeroing,
// typecasts or host adds, and K/V and dK/dV shift as whole tensors (two shifts each a step, not four).
CyclicRingGrads cyclic_ring_backward(const CyclicRingBackwardArgs& args);

}  // namespace ttml::ops::distributed
