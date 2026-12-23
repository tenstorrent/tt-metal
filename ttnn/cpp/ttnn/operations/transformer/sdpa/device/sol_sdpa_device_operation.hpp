// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/ccl/ccl_host_types.hpp"
#include "ttnn/operations/transformer/sdpa_config.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_device_operation_types.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_program_factory.hpp"

namespace ttnn::prim {

struct SolSDPADeviceOperation {
    using operation_attributes_t = SolSDPAParams;
    using tensor_args_t = SolSDPAInputs;
    using spec_return_value_t = SolSDPAResultSpec;
    using tensor_return_value_t = SolSDPAResult;
    using program_factory_t = std::variant<SolSDPAMeshWorkloadFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
    static tt::tt_metal::operation::OpPerformanceModelGeneral<Tensors> create_op_performance_model(
        const operation_attributes_t& args, const tensor_args_t& tensor_args, tensor_return_value_t& output_tensors);
};

SolSDPAResult sol_sdpa_prim(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    const ttnn::Tensor& pooled_k,
    std::optional<ttnn::Tensor> pooled_v,
    const ttnn::Tensor& thresholds,
    std::optional<ttnn::Tensor> persistent_output_buffer_k,
    std::optional<ttnn::Tensor> persistent_output_buffer_v,
    std::size_t logical_n,
    ttnn::operations::transformer::SDPAProgramConfig program_config,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    int32_t band,
    const std::vector<std::pair<uint32_t, uint32_t>>& sink_ranges,
    bool dense_prefix_queries,
    uint32_t block_size,
    const std::optional<ttnn::Tensor>& exact_block_mask,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    const std::optional<ttnn::Tensor>& density_stats,
    const tt::tt_metal::MemoryConfig& output_memory_config,
    uint32_t ring_size = 1,
    int32_t dim = 2,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore = {},
    uint32_t num_links = 1,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    const MeshDevice* mesh_device = nullptr,
    ttnn::ccl::Topology topology = ttnn::ccl::Topology::Ring,
    CoreCoord ccl_core_grid_offset = CoreCoord(0, 0),
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id = std::nullopt,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy = ttnn::ccl::CoreAllocationStrategy::ROW_MAJOR);

}  // namespace ttnn::prim
