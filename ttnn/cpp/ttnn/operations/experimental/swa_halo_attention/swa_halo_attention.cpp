// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention.hpp"
#include "device/swa_halo_attention_device_operation.hpp"

namespace ttnn::experimental {

Tensor swa_halo_attention(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& key_ring,
    const Tensor& value_ring,
    const Tensor& sink,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    uint32_t num_q_heads,
    uint32_t num_kv_heads,
    uint32_t head_dim,
    uint32_t v_head_dim,
    float scale,
    uint32_t window,
    uint32_t chunk,
    uint32_t cluster_axis,
    uint32_t num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<Tensor>& output_tensor) {
    prim::SwaHaloAttentionParams params{
        .num_q_heads = num_q_heads,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .v_head_dim = v_head_dim,
        .scale = scale,
        .window = window,
        .chunk = chunk,
        .cluster_axis = cluster_axis,
        .num_links = num_links,
        .compute_kernel_config = compute_kernel_config.value_or(tt::tt_metal::ComputeConfigDescriptor{
            .math_fidelity = tt::tt_metal::MathFidelity::HiFi4,
            .fp32_dest_acc_en = true,
            .math_approx_mode = false,
        }),
    };
    prim::SwaHaloAttentionInputs inputs{
        .q = q,
        .kv = kv,
        .key_ring = key_ring,
        .value_ring = value_ring,
        .sink = sink,
        .slot = slot,
        .start = start,
        .end = end,
        .output_tensor = output_tensor,
    };
    // Ultra-lightweight scalar guard before launch (avoids allocating output on obvious invalid args); full contract
    // runs once on program-cache miss inside validate_on_program_cache_miss.
    const uint32_t rows = q.logical_shape()[2];
    const auto* dev = q.device();
    if (dev == nullptr || num_q_heads != 16 || num_kv_heads != 2 || head_dim != 192 || v_head_dim != 128 ||
        window != 128 || cluster_axis >= dev->shape().dims() || dev->shape()[cluster_axis] != 2 ||
        rows * 2 != chunk || num_links < 1 || q.dtype() != tt::tt_metal::DataType::BFLOAT16 ||
        key_ring.dtype() != tt::tt_metal::DataType::BFLOAT8_B || !params.compute_kernel_config.fp32_dest_acc_en) {
        prim::check_swa_halo_attention_support_and_contract(params, inputs);
    }
    return prim::swa_halo_attention_prim(params, inputs);
}

}  // namespace ttnn::experimental
