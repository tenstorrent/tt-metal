// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "per_core_routed_expert_ffn_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/all_gather_async_device_operation.hpp"

// The routed experts and the all-gather of the rest of their x rows in one program: the all-gather on its worker and
// mux cores in the last rows of the grid, the experts on the rows above them. The experts' units are dealt in batches
// of global experts (e.g. heads; x's own rows first), and a core reads the gathered rows only once every all-gather
// worker has signalled that its part has landed, so the experts of the first batch run while the rest travels.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

struct MoeExpertsAllGatherParams {
    PerCoreRoutedExpertFfnParams experts;
    ttnn::experimental::prim::AllGatherAsyncParams all_gather;
    ttnn::experimental::prim::AllGatherAsyncInputs all_gather_inputs;
    uint32_t batches = 0;

    static constexpr auto attribute_names = std::forward_as_tuple("experts", "batches");
    auto attribute_values() const { return std::forward_as_tuple(experts, batches); }
};

struct MoeExpertsAllGatherInputs {
    PerCoreRoutedExpertFfnInputs experts;  // (no x_tail: the gathered rows are)
    Tensor x_rest;                         // gathered along the all-gather's dim: the experts' x_tail
};

// (the experts' output, the gathered x_rest)
using MoeExpertsAllGatherResult = std::vector<Tensor>;
using MoeExpertsAllGatherResultSpec = std::vector<tt::tt_metal::TensorSpec>;

struct MoeExpertsAllGatherProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const MoeExpertsAllGatherParams& op,
        const MoeExpertsAllGatherInputs& t,
        MoeExpertsAllGatherResult& out,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

namespace detail {
struct MoeExpertsAllGatherAdapterOperation {
    using operation_attributes_t = MoeExpertsAllGatherParams;
    using tensor_args_t = MoeExpertsAllGatherInputs;
    using spec_return_value_t = MoeExpertsAllGatherResultSpec;
    using tensor_return_value_t = MoeExpertsAllGatherResult;
};
}  // namespace detail

struct MoeExpertsAllGatherMeshWorkloadFactory {
    using descriptor_adapter_t =
        ttnn::device_operation::MeshDeviceOperationAdapter<detail::MoeExpertsAllGatherAdapterOperation>::
            DescriptorMeshWorkloadAdapter<MoeExpertsAllGatherProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const MoeExpertsAllGatherParams& op,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MoeExpertsAllGatherInputs& t,
        MoeExpertsAllGatherResult& out);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const MoeExpertsAllGatherParams& op,
        const MoeExpertsAllGatherInputs& t,
        MoeExpertsAllGatherResult& out);
};

struct MoeExpertsAllGatherDeviceOperation {
    using operation_attributes_t = MoeExpertsAllGatherParams;
    using tensor_args_t = MoeExpertsAllGatherInputs;
    using spec_return_value_t = MoeExpertsAllGatherResultSpec;
    using tensor_return_value_t = MoeExpertsAllGatherResult;
    using program_factory_t = std::variant<MoeExpertsAllGatherMeshWorkloadFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert

namespace ttnn::prim {

// (the experts' output (= output), x_rest gathered along dim over cluster_axis)
std::vector<ttnn::Tensor> moe_experts_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate_proj,
    const ttnn::Tensor& up_proj,
    const ttnn::Tensor& down_proj,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& global_expert_idx_table,
    const ttnn::Tensor& expert_region_offsets,
    const ttnn::Tensor& output,
    const std::optional<ttnn::Tensor>& x_row_index,
    uint32_t max_rows_per_expert,
    ttnn::operations::experimental::moe_block::per_core_routed_expert::RoutedExpertActivation activation,
    tt::tt_metal::MathFidelity math_fidelity,
    uint32_t batches,
    const ttnn::Tensor& x_rest,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel);

}  // namespace ttnn::prim
