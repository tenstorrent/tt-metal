// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// post_combine_reduce streamed into a ring reduce-scatter, one program per device.
//
// The reduce runs on the cores the reduce-scatter leaves free and writes its rows in num_row_batches batches, in
// order. After each batch its writers synchronize and signal the reduce-scatter readers, which run one ring
// traversal per batch (the batched producer path matmul_reduce_scatter_async uses). The reduce-scatter of batch b
// overlaps the reduce of batch b + 1. Each batch is a dim-0 slice of the staged [B, 1, rows / B, emb] tensor, whose
// tiles are laid out exactly as the unbatched [..., rows, emb] reduce output, and every tile crosses the ring in the
// direction and order of the unbatched reduce-scatter, so the result is bit-identical to post_combine_reduce followed
// by reduce_scatter.

#pragma once

#include <cstdint>
#include <variant>
#include <vector>

#include "post_combine_reduce_types.hpp"

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>
#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

struct PostCombineReduceScatterParams {
    PostCombineReduceParams reduce;
    uint32_t cluster_axis;
    uint32_t num_links;
    tt::tt_fabric::Topology topology;
    uint32_t num_row_batches;
    tt::tt_metal::MemoryConfig output_memory_config;
};

struct PostCombineReduceScatterDeviceOperation {
    using operation_attributes_t = PostCombineReduceScatterParams;
    using tensor_args_t = PostCombineReduceInputs;
    // Reduced rows, RS intermediate, RS output.
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;

    struct Program {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& operation_attributes,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& tensor_return_value,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };
    using program_factory_t = std::variant<Program>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);
};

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
    const tt::tt_metal::MemoryConfig& output_memory_config);

}  // namespace ttnn::prim
