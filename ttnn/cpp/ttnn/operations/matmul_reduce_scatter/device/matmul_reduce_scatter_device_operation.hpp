// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "matmul_reduce_scatter_device_operation_types.hpp"
#include "matmul_reduce_scatter_program_factory.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

struct MatmulReduceScatterDeviceOperation {
    using operation_attributes_t = MatmulReduceScatterParams;
    using tensor_args_t = MatmulReduceScatterInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<MatmulReduceScatterMeshWorkloadFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_miss(const operation_attributes_t& attrs, const tensor_args_t& tensor_args);
    static void validate_on_program_cache_hit(const operation_attributes_t& attrs, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args);
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args);
    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& attrs, const tensor_args_t& tensor_args);
};

// Caller checks (ValueError via std::invalid_argument), matching _check_caller in the Python entry.
// Returns canonical scatter_dim (-2 or -1) and group size G.
struct CallerCheckResult {
    int32_t scatter_dim = -2;
    uint32_t group_size = 0;
};

CallerCheckResult check_caller_inputs(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    ttnn::ccl::Topology topology,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    std::optional<tt::tt_fabric::FabricConfig> cached_fabric_config = std::nullopt);

// Support gate (UnsupportedAxisValue), matching SUPPORTED in the Python entry.
void check_support_contract(
    const Tensor& input_tensor,
    const Tensor& weight,
    int32_t cluster_axis,
    int32_t scatter_dim,
    ttnn::ccl::Topology topology,
    uint32_t num_links);

}  // namespace ttnn::operations::matmul_reduce_scatter

namespace ttnn::prim {

Tensor matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    const std::optional<Tensor>& output_tensor,
    const ttnn::operations::matmul_reduce_scatter::MatmulReduceScatterParams& params);

}  // namespace ttnn::prim
