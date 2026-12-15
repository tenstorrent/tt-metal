// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn.hpp"

#include "device/moe_experts_all_gather_device_operation.hpp"
#include "device/per_core_routed_expert_ffn_device_operation.hpp"
#include "ttnn/operations/creation/creation.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

ttnn::Tensor per_core_routed_expert_moe(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    uint32_t max_dispatched_tokens_per_expert,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation,
    const std::optional<ttnn::Tensor>& x_row_index,
    const std::optional<ttnn::Tensor>& output,
    uint32_t hidden_offset,
    uint32_t hidden_size,
    const std::optional<ttnn::Tensor>& dispatched_buffer_tail) {
    // The kernels keep the gate / up results in an fp32 dest for the activation and accumulate the down projection in
    // fp32: only the math fidelity is the caller's.
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    if (compute_kernel_config.has_value()) {
        TT_FATAL(
            compute_kernel_config->fp32_dest_acc_en,
            "per_core_routed_expert_moe accumulates in an fp32 dest: fp32_dest_acc_en must be True");
        math_fidelity = compute_kernel_config->math_fidelity;
    }
    const uint32_t d = down_proj.logical_shape()[-1];
    ttnn::Tensor out =
        output.has_value()
            ? *output
            : ttnn::empty(
                  ttnn::Shape(
                      {x_row_index.has_value()
                           ? x_row_index->logical_shape()[-1]
                           : static_cast<uint32_t>(
                                 (dispatched_buffer.logical_shape().volume() +
                                  (dispatched_buffer_tail.has_value() ? dispatched_buffer_tail->logical_shape().volume()
                                                                      : 0)) /
                                 d),
                       d}),
                  tt::tt_metal::DataType::BFLOAT16,
                  tt::tt_metal::Layout::ROW_MAJOR,
                  dispatched_buffer.device(),
                  tt::tt_metal::MemoryConfig{
                      tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    return ttnn::prim::per_core_routed_expert_moe(
        dispatched_buffer,
        gate_proj,
        up_proj,
        down_proj,
        expert_token_counts,
        global_expert_idx_table,
        expert_region_offsets,
        out,
        x_row_index,
        max_dispatched_tokens_per_expert,
        activation,
        math_fidelity,
        hidden_offset,
        hidden_size != 0 ? hidden_size : static_cast<uint32_t>(down_proj.logical_shape()[-2]) - hidden_offset,
        dispatched_buffer_tail);
}

std::tuple<ttnn::Tensor, ttnn::Tensor> moe_experts_all_gather(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    uint32_t max_dispatched_tokens_per_expert,
    const ttnn::Tensor& x_row_index,
    const ttnn::Tensor& dispatched_buffer_rest,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t batches,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config,
    RoutedExpertActivation activation) {
    tt::tt_metal::MathFidelity math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    if (compute_kernel_config.has_value()) {
        TT_FATAL(
            compute_kernel_config->fp32_dest_acc_en,
            "moe_experts_all_gather accumulates in an fp32 dest: fp32_dest_acc_en must be True");
        math_fidelity = compute_kernel_config->math_fidelity;
    }
    const uint32_t d = down_proj.logical_shape()[-1];
    ttnn::Tensor out = ttnn::empty(
        ttnn::Shape({x_row_index.logical_shape()[-1], d}),
        tt::tt_metal::DataType::BFLOAT16,
        tt::tt_metal::Layout::ROW_MAJOR,
        dispatched_buffer.device(),
        tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM});
    auto res = ttnn::prim::moe_experts_all_gather(
        dispatched_buffer,
        gate_proj,
        up_proj,
        down_proj,
        expert_token_counts,
        global_expert_idx_table,
        expert_region_offsets,
        out,
        x_row_index,
        max_dispatched_tokens_per_expert,
        activation,
        math_fidelity,
        batches,
        dispatched_buffer_rest,
        dim,
        cluster_axis,
        multi_device_global_semaphore,
        barrier_semaphore,
        num_links,
        topology,
        chunks_per_sync,
        num_workers_per_link,
        num_buffers_per_channel);
    return {res[0], res[1]};
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
