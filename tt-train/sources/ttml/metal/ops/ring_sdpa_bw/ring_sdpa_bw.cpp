// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ring_sdpa_bw.hpp"

#include "device/ring_sdpa_bw_kv_device_operation.hpp"
#include "device/ring_sdpa_bw_q_device_operation.hpp"

namespace ttml::metal {
using RingDirection = ttml::metal::ops::ring_sdpa_bw::RingDirection;

void ring_sdpa_bw(
    RingSDPABwInputs inputs,
    uint32_t ring_size,
    uint32_t ring_axis,
    uint32_t step,
    AttentionMaskType mask_type,
    RingDirection ring_direction,
    ops::RingLoadBalancing load_balancing) {
    ops::ring_sdpa_bw::q::RingSDPABwQInputs q_inputs{
        .grad_output = inputs.grad_output,
        .attn_output = std::move(inputs.attn_output),
        .query = inputs.query,
        .key = inputs.key,
        .value = inputs.value,
        .intermediates = inputs.intermediates,
        .grad_query = std::move(inputs.grad_query)};

    // Q kernel first: computes grad_Q and u_scaler = rowsum(dO * O)
    const auto bw_q_outputs = ttnn::prim::ttml_ring_sdpa_bw_q(
        std::move(q_inputs), ring_size, ring_axis, step, mask_type, ring_direction, load_balancing);

    ops::ring_sdpa_bw::kv::RingSDPABwKVInputs kv_inputs{
        .grad_output = std::move(inputs.grad_output),
        .query = std::move(inputs.query),
        .key = std::move(inputs.key),
        .value = std::move(inputs.value),
        .intermediates = std::move(inputs.intermediates),
        .grad_key = std::move(inputs.grad_key),
        .grad_value = std::move(inputs.grad_value),
        .u_scaler = bw_q_outputs.u_scaler};

    // KV kernel: uses precomputed u_scaler for each device's assigned Q sub-range
    ttnn::prim::ttml_ring_sdpa_bw_kv(
        std::move(kv_inputs), ring_size, ring_axis, step, mask_type, ring_direction, load_balancing);
}

}  // namespace ttml::metal
