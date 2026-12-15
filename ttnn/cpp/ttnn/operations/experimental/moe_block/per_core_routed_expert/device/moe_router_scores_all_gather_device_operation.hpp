// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "moe_routing_device_operation.hpp"
#include "moe_routing_index_all_gather_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/device/all_gather_async_device_operation.hpp"

// The router scores and an independent all-gather in one program: the all-gather on its worker and mux cores in the
// last rows of the grid, the router scores on the rows above them.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

struct MoeRouterScoresAllGatherParams {
    MoeRouterScoresDeviceOperation::operation_attributes_t scores;
    ttnn::experimental::prim::AllGatherAsyncParams all_gather;
    ttnn::experimental::prim::AllGatherAsyncInputs all_gather_inputs;
    // with the fused top-k: the all-gather's workers also gather the routing once the router cores have written it
    // (a second phase on the same fabric connections; output 3: [1, H, ring_size * T, 3 top_k], the routing
    // all-gathered on dim 2)
    bool gather_routing = false;
    // with the fused top-k, > 0: the router's reader also packs x's heads [pack_rest_from, H) (moe_pack_rows'
    // layout; the last output, [1, H - pack_rest_from, T * d / 32, 32])
    uint32_t pack_rest_from = 0;

    static constexpr auto attribute_names =
        std::forward_as_tuple("apply_sigmoid", "top_k", "route_scale", "gather_routing", "pack_rest_from");
    auto attribute_values() const {
        return std::forward_as_tuple(
            scores.apply_sigmoid, scores.top_k, scores.route_scale, gather_routing, pack_rest_from);
    }
};

struct MoeRouterScoresAllGatherInputs {
    Tensor x;
    Tensor gate;
    Tensor bias;
    Tensor rows;  // the tensor to all-gather
};

// (scores, biased scores, gathered rows); with the fused top-k (scores.top_k > 0): (routing, routing, gathered rows)
using MoeRouterScoresAllGatherResult = std::vector<Tensor>;
using MoeRouterScoresAllGatherResultSpec = std::vector<tt::tt_metal::TensorSpec>;

struct MoeRouterScoresAllGatherProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const MoeRouterScoresAllGatherParams& op,
        const MoeRouterScoresAllGatherInputs& t,
        MoeRouterScoresAllGatherResult& out,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

namespace detail {
struct MoeRouterScoresAllGatherAdapterOperation {
    using operation_attributes_t = MoeRouterScoresAllGatherParams;
    using tensor_args_t = MoeRouterScoresAllGatherInputs;
    using spec_return_value_t = MoeRouterScoresAllGatherResultSpec;
    using tensor_return_value_t = MoeRouterScoresAllGatherResult;
};
}  // namespace detail

// Tensor addresses are buffer bindings (patched on a cache hit); the all-gather's GlobalSemaphores are per call and
// not in the program hash, so they are re-applied on every hit.
struct MoeRouterScoresAllGatherMeshWorkloadFactory {
    using descriptor_adapter_t =
        ttnn::device_operation::MeshDeviceOperationAdapter<detail::MoeRouterScoresAllGatherAdapterOperation>::
            DescriptorMeshWorkloadAdapter<MoeRouterScoresAllGatherProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const MoeRouterScoresAllGatherParams& op,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MoeRouterScoresAllGatherInputs& t,
        MoeRouterScoresAllGatherResult& out);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const MoeRouterScoresAllGatherParams& op,
        const MoeRouterScoresAllGatherInputs& t,
        MoeRouterScoresAllGatherResult& out);
};

struct MoeRouterScoresAllGatherDeviceOperation {
    using operation_attributes_t = MoeRouterScoresAllGatherParams;
    using tensor_args_t = MoeRouterScoresAllGatherInputs;
    using spec_return_value_t = MoeRouterScoresAllGatherResultSpec;
    using tensor_return_value_t = MoeRouterScoresAllGatherResult;
    using program_factory_t = std::variant<MoeRouterScoresAllGatherMeshWorkloadFactory>;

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

// (scores, biased scores, rows gathered along dim over cluster_axis)
std::vector<ttnn::Tensor> moe_router_scores_all_gather(
    const ttnn::Tensor& x,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& bias,
    bool apply_sigmoid,
    const ttnn::Tensor& rows,
    int32_t dim,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const std::optional<GlobalSemaphore>& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    std::optional<uint32_t> chunks_per_sync,
    std::optional<uint32_t> num_workers_per_link,
    std::optional<uint32_t> num_buffers_per_channel,
    uint32_t top_k = 0,
    float route_scale = 1.0f,
    bool gather_routing = false,
    uint32_t pack_rest_from = 0,
    bool index_ranks = false);

}  // namespace ttnn::prim
