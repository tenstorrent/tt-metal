// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "combine_fabric2d.hpp"
#include "device/combine_fabric2d_device_operation.hpp"
#include "device/kernels/dataflow/combine_fabric2d_kernel_interface.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::combine_fabric2d {

ttnn::Tensor combine_fabric2d(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& dispatched_metadata,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_offsets,
    uint32_t experts_per_chip,
    uint32_t num_experts_per_tok,
    uint32_t seq_len_per_chip,
    uint32_t cluster_axis,
    uint32_t num_links,
    uint32_t fwd_reduction,
    tt::tt_fabric::Topology topology,
    const tt::tt_metal::MemoryConfig& memory_config,
    const std::optional<ttnn::Tensor>& forwarding_buffer) {
    return ttnn::prim::combine_fabric2d(
        dispatched_buffer.device(),
        dispatched_buffer,
        dispatched_metadata,
        expert_token_counts,
        expert_region_offsets,
        expert_offsets,
        experts_per_chip,
        num_experts_per_tok,
        seq_len_per_chip,
        cluster_axis,
        num_links,
        fwd_reduction,
        topology,
        memory_config,
        forwarding_buffer);
}

ttnn::Tensor combine_fabric2d_buffers(
    ttnn::MeshDevice* mesh_device,
    uint32_t emb_dim,
    uint32_t seq_len_per_chip,
    uint32_t experts_per_chip,
    uint32_t num_experts_per_tok,
    uint32_t cluster_axis,
    uint32_t num_links,
    uint32_t fwd_reduction) {
    // The op's own checks on the values the buffer size depends on, which would otherwise not run until the first call.
    TT_FATAL(
        num_links >= 1 && num_links <= 4,
        "combine_fabric2d_buffers: num_links must be between 1 and 4 (got {})",
        num_links);
    TT_FATAL(fwd_reduction >= 1, "combine_fabric2d_buffers: fwd_reduction must be >= 1 (got {})", fwd_reduction);
    TT_FATAL(
        cluster_axis < mesh_device->shape().dims(),
        "combine_fabric2d_buffers: axis {} is out of range for a {} mesh",
        cluster_axis,
        mesh_device->shape());
    // Only the fields the buffer spec reads.
    const CombineFabric2dParams params{
        .device = mesh_device,
        .experts_per_chip = experts_per_chip,
        .num_experts_per_tok = num_experts_per_tok,
        .seq_len_per_chip = seq_len_per_chip,
        .axis = cluster_axis,
        .num_links = num_links,
        .fwd_reduction = fwd_reduction,
    };
    // Tokens move as TOKEN_DTYPE whatever the dispatched dtype (token_size_bytes).
    const uint32_t token_bytes = emb_dim * static_cast<uint32_t>(tt::datum_size(token_data_format()));
    return create_device_tensor(forwarding_buffer_spec(params, token_bytes), mesh_device);
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::combine_fabric2d
