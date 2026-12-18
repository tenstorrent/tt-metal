// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "swa_halo_attention.hpp"

#include <cstdlib>
#include <string>

#include <tt-metalium/experimental/fabric/fabric.hpp>

#include "device/swa_halo_attention_device_operation.hpp"

namespace ttnn {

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
    double scale,
    uint32_t window,
    uint32_t chunk,
    int64_t cluster_axis,
    int64_t num_links,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config,
    const std::optional<Tensor>& output_tensor) {
    namespace op = operations::swa_halo_attention;
    // Perf ablation switches, read per call as the Python did (empty in production).
    const char* ablate = std::getenv("SWA_ABLATE");  // NOLINT(concurrency-mt-unsafe)
    op::SwaHaloAttentionParams params{
        .num_q_heads = num_q_heads,
        .num_kv_heads = num_kv_heads,
        .head_dim = head_dim,
        .v_head_dim = v_head_dim,
        .scale = scale,
        .window = window,
        .chunk = chunk,
        .cluster_axis = cluster_axis,
        .num_links = num_links,
        .compute_kernel_config = op::default_compute_kernel_config(),
        .fabric_2d = !tt::tt_fabric::is_1d_fabric_config(tt::tt_fabric::GetFabricConfig()),
        .ablate = ablate != nullptr ? std::string(ablate) : std::string(),
    };
    if (compute_kernel_config.has_value()) {
        params.compute_kernel_config = *compute_kernel_config;
    }
    const op::SwaHaloAttentionInputs inputs{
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
    // The framework allocates the output before it validates, so the contract is checked here first.
    op::check_support(params, inputs);
    return ttnn::prim::swa_halo_attention(params, inputs);
}

}  // namespace ttnn
