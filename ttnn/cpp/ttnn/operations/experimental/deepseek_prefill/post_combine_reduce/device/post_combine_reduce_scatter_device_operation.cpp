// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "post_combine_reduce_scatter_device_operation.hpp"

#include <tt-metalium/data_formats/tile_constants.hpp>

#include "post_combine_reduce_device_operation.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/common/host/ccl_topology_utils.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

void PostCombineReduceScatterDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    PostCombineReduceDeviceOperation::validate_on_program_cache_hit(operation_attributes.reduce, tensor_args);
}

void PostCombineReduceScatterDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    PostCombineReduceDeviceOperation::validate_on_program_cache_miss(operation_attributes.reduce, tensor_args);
    TT_FATAL(
        operation_attributes.topology == tt::tt_fabric::Topology::Ring,
        "post_combine_reduce_scatter needs a ring topology on cluster axis {}",
        operation_attributes.cluster_axis);
    const auto reduced =
        PostCombineReduceDeviceOperation::compute_output_specs(operation_attributes.reduce, tensor_args);
    const uint32_t emb_dim = reduced.logical_shape()[-1];
    const uint32_t num_rows = reduced.logical_shape().volume() / emb_dim;
    const uint32_t ring_size =
        ::ttnn::ccl::get_topological_dimension(tensor_args.combine_output, operation_attributes.cluster_axis);
    TT_FATAL(
        emb_dim % (ring_size * tt::constants::TILE_WIDTH) == 0,
        "emb_dim {} must split into {} whole-tile slices",
        emb_dim,
        ring_size);
    TT_FATAL(
        operation_attributes.num_row_batches > 0 &&
            num_rows % (operation_attributes.num_row_batches * tt::constants::TILE_HEIGHT) == 0,
        "{} rows must split into {} row batches of whole tiles",
        num_rows,
        operation_attributes.num_row_batches);
}

PostCombineReduceScatterDeviceOperation::spec_return_value_t
PostCombineReduceScatterDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto reduced =
        PostCombineReduceDeviceOperation::compute_output_specs(operation_attributes.reduce, tensor_args);
    const uint32_t emb_dim = reduced.logical_shape()[-1];
    const uint32_t num_row_batches = operation_attributes.num_row_batches;
    const uint32_t batch_rows = reduced.logical_shape().volume() / emb_dim / num_row_batches;
    const uint32_t ring_size =
        ::ttnn::ccl::get_topological_dimension(tensor_args.combine_output, operation_attributes.cluster_axis);

    const tt::tt_metal::TensorLayout staged_layout(
        reduced.data_type(), tt::tt_metal::PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG);
    const ttnn::Shape staged_shape({num_row_batches, 1, batch_rows, emb_dim});
    return {
        tt::tt_metal::TensorSpec(staged_shape, staged_layout),
        tt::tt_metal::TensorSpec(staged_shape, staged_layout),
        tt::tt_metal::TensorSpec(
            ttnn::Shape({num_row_batches, 1, batch_rows, emb_dim / ring_size}),
            tt::tt_metal::TensorLayout(
                reduced.data_type(),
                tt::tt_metal::PageConfig(Layout::TILE),
                operation_attributes.output_memory_config)),
    };
}

PostCombineReduceScatterDeviceOperation::tensor_return_value_t
PostCombineReduceScatterDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    tensor_return_value_t tensors;
    for (const auto& spec : compute_output_specs(operation_attributes, tensor_args)) {
        tensors.push_back(create_device_tensor(spec, tensor_args.combine_output.device()));
    }
    return tensors;
}

std::vector<tt::tt_metal::TensorTopology> PostCombineReduceScatterDeviceOperation::compute_output_topologies(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    using tt::tt_metal::TensorTopology;
    // Reduced rows: union label; output: its reduce_scatter.
    const auto& combine_topology = tensor_args.combine_output.tensor_topology();
    std::vector<std::reference_wrapper<const TensorTopology>> operands{
        std::cref(combine_topology), std::cref(tensor_args.weights.tensor_topology())};
    if (tensor_args.indices.has_value()) {
        operands.emplace_back(tensor_args.indices->tensor_topology());
        operands.emplace_back(tensor_args.expert_dispatch_table->tensor_topology());
    }
    TensorTopology reduced_topology =
        ttnn::operations::ccl::common::union_topology(operands, combine_topology.mesh_coords());
    TensorTopology output_topology = ttnn::operations::ccl::common::reduce_scatter_output_topology(
                                         reduced_topology,
                                         operation_attributes.cluster_axis,
                                         tensor_args.combine_output.device()->shape(),
                                         /*tensor_rank=*/4,
                                         /*scatter_dim=*/3)
                                         .value_or(reduced_topology);
    return {reduced_topology, reduced_topology, std::move(output_topology)};
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce

namespace ttnn::prim {

std::vector<ttnn::Tensor> post_combine_reduce_scatter(
    const ttnn::Tensor& combine_output,
    const ttnn::Tensor& weights,
    const std::optional<ttnn::Tensor>& indices,
    const std::optional<ttnn::Tensor>& expert_dispatch_table,
    uint32_t expert_dim,
    uint32_t cluster_axis,
    uint32_t num_links,
    tt::tt_fabric::Topology topology,
    uint32_t num_row_batches,
    const tt::tt_metal::MemoryConfig& output_memory_config) {
    namespace pcr = ttnn::operations::experimental::deepseek_prefill::post_combine_reduce;
    using OperationType = pcr::PostCombineReduceScatterDeviceOperation;

    return ttnn::device_operation::launch<OperationType>(
        pcr::PostCombineReduceScatterParams{
            .reduce = {.expert_dim = expert_dim, .output_memory_config = ttnn::DRAM_MEMORY_CONFIG},
            .cluster_axis = cluster_axis,
            .num_links = num_links,
            .topology = topology,
            .num_row_batches = num_row_batches,
            .output_memory_config = output_memory_config},
        pcr::PostCombineReduceInputs{
            .combine_output = combine_output,
            .weights = weights,
            .indices = indices,
            .expert_dispatch_table = expert_dispatch_table});
}

}  // namespace ttnn::prim
