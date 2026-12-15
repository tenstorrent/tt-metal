// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "moe_routing_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/all_gather_async_device_operation.hpp"

// The routing index and an independent all-gather in one program: the all-gather on its worker and mux cores in the
// last rows of the grid, the routing index on the rows above them.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

// The all-gather as the first descriptor of a merged program (its reader and writer are kernels 0 and 1). Returns the
// descriptor and the grid rows above it, free for the fused op.
struct AllGatherPart {
    tt::tt_metal::ProgramDescriptor desc;
    uint32_t free_rows = 0;
};
AllGatherPart all_gather_part_descriptor(
    const ttnn::experimental::prim::AllGatherAsyncParams& ag,
    const ttnn::MeshCoordinate& coord,
    const Tensor& x,
    Tensor& gathered);

// The all-gather's GlobalSemaphores (per call, not in the program hash) re-applied to a cached merged program.
void apply_all_gather_part_semaphores(
    tt::tt_metal::Program& program, const ttnn::experimental::prim::AllGatherAsyncParams& ag);

// all_gather_async's minimal default operation arguments for x (no persistent buffer, x's memory config).
std::tuple<ttnn::experimental::prim::AllGatherAsyncParams, ttnn::experimental::prim::AllGatherAsyncInputs>
all_gather_part_args(
    const Tensor& x,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel);

struct MoeRoutingIndexAllGatherParams {
    MoeRoutingIndexDeviceOperation::operation_attributes_t index;
    ttnn::experimental::prim::AllGatherAsyncParams all_gather;
    ttnn::experimental::prim::AllGatherAsyncInputs all_gather_inputs;

    static constexpr auto attribute_names =
        std::forward_as_tuple("num_experts", "ring_size", "experts_per_device", "index_opts");
    auto attribute_values() const {
        return std::forward_as_tuple(index.num_experts, index.ring_size, index.experts_per_device, index.index_opts);
    }
};

struct MoeRoutingIndexAllGatherInputs {
    Tensor indices;
    Tensor global_expert_idx_table;
    Tensor x;
    std::optional<Tensor> counts_all = std::nullopt;  // the index merged from the senders' ranks (MoeRoutingIndex)
    std::optional<Tensor> combine_pairs = std::nullopt;  // written too (MoeRoutingIndex, combine_pairs_spec)
};

// (expert_token_counts, expert_region_offsets, x_row_index, combine_row_index, gathered x)
using MoeRoutingIndexAllGatherResult = std::vector<Tensor>;
using MoeRoutingIndexAllGatherResultSpec = std::vector<tt::tt_metal::TensorSpec>;

struct MoeRoutingIndexAllGatherProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const MoeRoutingIndexAllGatherParams& op,
        const MoeRoutingIndexAllGatherInputs& t,
        MoeRoutingIndexAllGatherResult& out,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

namespace detail {
struct MoeRoutingIndexAllGatherAdapterOperation {
    using operation_attributes_t = MoeRoutingIndexAllGatherParams;
    using tensor_args_t = MoeRoutingIndexAllGatherInputs;
    using spec_return_value_t = MoeRoutingIndexAllGatherResultSpec;
    using tensor_return_value_t = MoeRoutingIndexAllGatherResult;
};
}  // namespace detail

// Tensor addresses are buffer bindings (patched on a cache hit); the all-gather's GlobalSemaphores are per call and
// not in the program hash, so they are re-applied on every hit.
struct MoeRoutingIndexAllGatherMeshWorkloadFactory {
    using descriptor_adapter_t =
        ttnn::device_operation::MeshDeviceOperationAdapter<detail::MoeRoutingIndexAllGatherAdapterOperation>::
            DescriptorMeshWorkloadAdapter<MoeRoutingIndexAllGatherProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const MoeRoutingIndexAllGatherParams& op,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MoeRoutingIndexAllGatherInputs& t,
        MoeRoutingIndexAllGatherResult& out);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const MoeRoutingIndexAllGatherParams& op,
        const MoeRoutingIndexAllGatherInputs& t,
        MoeRoutingIndexAllGatherResult& out);
};

struct MoeRoutingIndexAllGatherDeviceOperation {
    using operation_attributes_t = MoeRoutingIndexAllGatherParams;
    using tensor_args_t = MoeRoutingIndexAllGatherInputs;
    using spec_return_value_t = MoeRoutingIndexAllGatherResultSpec;
    using tensor_return_value_t = MoeRoutingIndexAllGatherResult;
    using program_factory_t = std::variant<MoeRoutingIndexAllGatherMeshWorkloadFactory>;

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

// (expert_token_counts, expert_region_offsets, x_row_index, combine_row_index, x gathered along dim over cluster_axis)
std::vector<ttnn::Tensor> moe_routing_index_all_gather(
    const ttnn::Tensor& indices,
    const ttnn::Tensor& global_expert_idx_table,
    uint32_t num_experts,
    uint32_t ring_size,
    uint32_t experts_per_device,
    const ttnn::Tensor& x,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    const std::optional<ttnn::Tensor>& counts_all = std::nullopt,
    const std::optional<ttnn::Tensor>& combine_pairs = std::nullopt);

}  // namespace ttnn::prim
