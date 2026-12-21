// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ttnn/operation.hpp"

#include "ttnn/operations/matmul/device/matmul_device_operation_types.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_program_factory.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_1d_program_factory.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_dram_sharded_program_factory.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_batched_hs_dram_sharded_program_factory.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_optimized_program_factory.hpp"

namespace ttnn::prim {

struct MatmulDeviceOperation {
    using operation_attributes_t = MatmulParams;
    using tensor_args_t = MatmulInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;

    using program_factory_t = std::variant<
        MatmulMultiCoreProgramFactory,
        MatmulMultiCoreReuseOptimizedProgramFactory,
        MatmulMultiCoreReuseMcast1DProgramFactory,
        MatmulMeshWorkloadMultiCoreReuseMcast1DProgramFactory,  // GlobalCircularBuffer in1
        MatmulMultiCoreReuseMcast2DProgramFactory,
        MatmulMultiCoreReuseMultiCastDRAMShardedProgramFactory,
        MatmulMultiCoreReuseBatchedHSDRAMShardedProgramFactory>;

    static program_factory_t select_program_factory(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static void validate_on_program_cache_miss(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static spec_return_value_t compute_output_specs(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // The output's mesh label when the default label (the union of the operands' labels, each Shard keeping its dim
    // number) would be wrong: a transposed operand, whose Shard lands on another output dim than the one it names, or
    // operands split on their contracted dim K, whose output holds partial sums. Empty otherwise, which leaves
    // launch() its default label. See the definition for the rules.
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    // NOTE: intentionally NOT named compute_program_hash so the device-operation framework does
    // NOT detect a custom program-cache hash (DeviceOperationWithCustomProgramCacheConcept) and
    // instead keys the program cache on the default hash (attributes + tensor_args). This helper is
    // retained only for the experimental descriptor interface (models/experimental/ops/descriptors),
    // which computes its own cache key and reaches it through the pybind name "compute_program_hash".
    static ttsl::hash::hash_t compute_descriptor_program_hash(
        const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args);

    static tt::tt_metal::operation::OpPerformanceModelGeneral<tensor_return_value_t> create_op_performance_model(
        const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
};

// The in1 transport and output geometry that mcast_in0 over prefetcher_pipes requires: one output block
// per worker, pipes of one kind and ring size whose ring holds the reader's lookahead, and, for DRAM-sender
// pipes, a receiver-contiguous weight whose shards match this matmul's per-worker blocks.
void validate_prefetcher_pipes_mcast_in0_geometry(
    const ttnn::PrefetcherPipeList& prefetcher_pipes,
    const Tensor& input_tensor_b,
    const tt::tt_metal::Tile& in1_tile,
    const operations::matmul::MatmulMultiCoreReuseMultiCast1DProgramConfig& program_config);

MatmulParams create_matmul_attributes(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const MatmulParams& parameters,
    const std::vector<std::optional<Tensor>>& optional_output_tensors);

}  // namespace ttnn::prim

namespace ttnn::prim {

MatmulDeviceOperation::tensor_return_value_t matmul(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    const std::optional<Tensor>& bias = std::nullopt,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const MatmulParams& attributes = MatmulParams());

MatmulDeviceOperation::tensor_return_value_t matmul(
    const std::vector<Tensor>& input_tensors,
    const std::optional<Tensor>& optional_output_tensor = std::nullopt,
    const MatmulParams& attributes = MatmulParams());

}  // namespace ttnn::prim
