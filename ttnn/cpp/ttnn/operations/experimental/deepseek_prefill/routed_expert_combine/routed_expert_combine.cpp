// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_combine.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

#include "device/routed_expert_combine_device_operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/creation/creation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

ttnn::Tensor routed_expert_combine(
    const ttnn::Tensor& dispatched_buffer,
    const ttnn::Tensor& dispatched_metadata,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& expert_token_counts,
    const ttnn::Tensor& global_expert_idx_table,
    const std::vector<ttnn::Tensor>& up_projs,
    const std::vector<ttnn::Tensor>& down_projs,
    const std::vector<ttnn::Tensor>& norm_scales,
    float epsilon,
    uint32_t max_dispatched_tokens_per_expert,
    uint32_t dispatch_group_size,
    uint32_t num_experts_per_tok,
    uint32_t seq_len_per_chip,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    unified_routed_expert_ffn::RoutedExpertActivation activation,
    uint32_t cluster_axis,
    uint32_t num_links,
    tt::tt_fabric::Topology topology) {
    auto* mesh_device = dispatched_buffer.device();
    const auto grid = mesh_device->compute_with_storage_grid_size();
    TT_FATAL(
        grid.y > unified_routed_expert_ffn::kCoreGridY,
        "Combine needs a core row below the experts' {}, got a {}-row grid",
        unified_routed_expert_ffn::kCoreGridY,
        grid.y);
    const uint32_t combine_row = unified_routed_expert_ffn::kCoreGridY;
    const auto experts_per_chip = static_cast<uint32_t>(up_projs.size());
    const ttnn::Tensor expert_output = ttnn::empty(
        dispatched_buffer.logical_shape(),
        tt::tt_metal::DataType::BFLOAT8_B,
        tt::tt_metal::Layout::TILE,
        mesh_device,
        ttnn::DRAM_MEMORY_CONFIG);

    return ttnn::prim::routed_expert_combine(
        RoutedExpertCombineParams{
            .experts =
                {.m_tiles = tt::div_up(max_dispatched_tokens_per_expert, tt::constants::TILE_HEIGHT),
                 .experts_per_chip = experts_per_chip,
                 .x_is_row_major = true,
                 .activation = activation,
                 .compute_kernel_config = compute_kernel_config,
                 .fp32_dest_acc_en = compute_kernel_config.fp32_dest_acc_en,
                 .math_fidelity = compute_kernel_config.math_fidelity},
            .combine =
                {.dispatch_group_size = dispatch_group_size,
                 .experts_per_chip = experts_per_chip,
                 .num_experts_per_tok = num_experts_per_tok,
                 .seq_len_per_chip = seq_len_per_chip,
                 .axis = cluster_axis,
                 .num_links = num_links,
                 .topology = ::ttnn::ccl::get_usable_topology(dispatched_buffer, topology, cluster_axis),
                 .output_mem_config = ttnn::DRAM_MEMORY_CONFIG,
                 .worker_core_range_set = CoreRangeSet(CoreRange({0, combine_row}, {grid.x - 1, combine_row})),
                 .init_zeros = false,
                 .norm_epsilon = epsilon,
                 .num_expert_writers = unified_routed_expert_ffn::kCoreGridX * unified_routed_expert_ffn::kCoreGridY}},
        RoutedExpertCombineInputs{
            .experts =
                {.x = dispatched_buffer,
                 .up_projs = up_projs,
                 .down_projs = down_projs,
                 .counts = expert_token_counts,
                 .global_expert_idx_table = global_expert_idx_table,
                 .output = expert_output,
                 .expert_region_offsets = expert_region_offsets},
            .dispatched_metadata = dispatched_metadata,
            .norm_scales = norm_scales});
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine
