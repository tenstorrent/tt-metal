// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "moe_routing_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_minimal_async_op_device_operation_types.hpp"

// The combine and a reduce-scatter of its output in one program, the way matmul_reduce_scatter_async pairs a matmul
// with it: reduce_scatter_minimal_async's ring kernels (unchanged, on their worker and mux cores in the last rows of
// the grid, with an input-shaped tiled intermediate as ttnn.reduce_scatter uses) and the combine on the rows above.
// The combine's rows are num_batches equal batches, [B, 1, T, d], written batch after batch; after each batch the
// combine signals the reduce-scatter, which reduces that batch while the next is combined.
namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

struct MoeRoutedCombineReduceScatterParams {
    MoeRoutedCombineDeviceOperation::operation_attributes_t combine;
    ttnn::experimental::prim::ReduceScatterMinimalAsyncParams reduce_scatter;
    uint32_t num_batches = 1;
    // the combine hands its rows to the reduce-scatter through an L1 staging buffer (else through the combined
    // tensor in DRAM)
    bool l1_handover = true;

    static constexpr auto attribute_names = std::forward_as_tuple("output_dtype", "num_batches", "l1_handover");
    auto attribute_values() const { return std::forward_as_tuple(combine.output_dtype, num_batches, l1_handover); }
};

using MoeRoutedCombineReduceScatterInputs = MoeRoutedCombineDeviceOperation::tensor_args_t;

// (combined [B, 1, T, d], the reduce-scatter's intermediate (same spec), the reduce-scatter's output
// [B, 1, T / ring, d])
using MoeRoutedCombineReduceScatterResult = std::vector<Tensor>;
using MoeRoutedCombineReduceScatterResultSpec = std::vector<tt::tt_metal::TensorSpec>;

struct MoeRoutedCombineReduceScatterProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const MoeRoutedCombineReduceScatterParams& op,
        const MoeRoutedCombineReduceScatterInputs& t,
        MoeRoutedCombineReduceScatterResult& out,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

namespace detail {
struct MoeRoutedCombineReduceScatterAdapterOperation {
    using operation_attributes_t = MoeRoutedCombineReduceScatterParams;
    using tensor_args_t = MoeRoutedCombineReduceScatterInputs;
    using spec_return_value_t = MoeRoutedCombineReduceScatterResultSpec;
    using tensor_return_value_t = MoeRoutedCombineReduceScatterResult;
};
}  // namespace detail

// Tensor addresses are buffer bindings (patched on a cache hit); the reduce-scatter's GlobalSemaphores are not in the
// program hash, so they are re-applied on every hit.
struct MoeRoutedCombineReduceScatterMeshWorkloadFactory {
    using descriptor_adapter_t =
        ttnn::device_operation::MeshDeviceOperationAdapter<detail::MoeRoutedCombineReduceScatterAdapterOperation>::
            DescriptorMeshWorkloadAdapter<MoeRoutedCombineReduceScatterProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const MoeRoutedCombineReduceScatterParams& op,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const MoeRoutedCombineReduceScatterInputs& t,
        MoeRoutedCombineReduceScatterResult& out);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const MoeRoutedCombineReduceScatterParams& op,
        const MoeRoutedCombineReduceScatterInputs& t,
        MoeRoutedCombineReduceScatterResult& out);
};

struct MoeRoutedCombineReduceScatterDeviceOperation {
    using operation_attributes_t = MoeRoutedCombineReduceScatterParams;
    using tensor_args_t = MoeRoutedCombineReduceScatterInputs;
    using spec_return_value_t = MoeRoutedCombineReduceScatterResultSpec;
    using tensor_return_value_t = MoeRoutedCombineReduceScatterResult;
    using program_factory_t = std::variant<MoeRoutedCombineReduceScatterMeshWorkloadFactory>;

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

// The reduce-scatter's output [B, 1, T / ring, d] (B = num_batches, T = rows / B). The semaphores are the caller's and
// must be dedicated to this op (see moe_routing.hpp).
ttnn::Tensor moe_routed_combine_reduce_scatter(
    const ttnn::Tensor& expert_output,
    const ttnn::Tensor& combine_row_index,
    const ttnn::Tensor& weights,
    tt::tt_metal::DataType output_dtype,
    uint32_t num_batches,
    uint32_t cluster_axis,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    const GlobalSemaphore& barrier_semaphore,
    uint32_t num_links,
    ttnn::ccl::Topology topology,
    bool l1_handover = true,
    bool pair_lists = false);

}  // namespace ttnn::prim
