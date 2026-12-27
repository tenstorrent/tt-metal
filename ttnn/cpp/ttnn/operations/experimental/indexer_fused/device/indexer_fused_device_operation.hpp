// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "indexer_fused_device_operation_types.hpp"
#include "indexer_fused_planner.hpp"
#include "indexer_fused_program_factory.hpp"

namespace ttnn::operations::experimental::indexer_fused {

// The fused DSA indexer stem: k (LayerNorm'd, written into index_kv_cache), weights (1, 1, S/G, H) and
// q (1, H, S/G, 128), one program per mesh range (per-device runtime args) or per chip where they do not merge.
//
// Call order (ttnn/api/ttnn/device_operation.hpp): create_output_tensors, compute_program_hash, then on a hit
// validate_on_program_cache_hit and the factory's override_runtime_arguments, on a miss
// validate_on_program_cache_miss and the factory's create_descriptor. The support contract and the caller
// errors are checked by the public entry before anything is allocated.
struct IndexerFusedDeviceOperation {
    using operation_attributes_t = IndexerFusedParams;
    using tensor_args_t = IndexerFusedInputs;
    using spec_return_value_t = IndexerFusedSpecs;
    using tensor_return_value_t = IndexerFusedOutputs;
    using program_factory_t = std::variant<IndexerFusedMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // Every tensor on the full mesh, the given outputs and the in-place refusal; the same on a hit (the key fixes the
    // plan, not where the tensors are stored).
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    // The labels of the ops the stem replaces: q as linear(qr, wq_b) labels it; weights as
    // matmul_reduce_scatter_prefill labels hidden_states @ weights_proj reduce-scattered over tp_axis along the rows
    // (dim 2).
    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The planner inputs of a call (everything its geometry depends on, without the L1 budget).
planner::PlanInputs plan_inputs_of(
    const IndexerFusedParams& attrs,
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& k_norm_weight,
    const Tensor& index_kv_cache);

// The memoized plan of a launched call (attributes carry the solved blocking).
std::shared_ptr<const planner::Plan> plan_of(const IndexerFusedParams& attrs, const IndexerFusedInputs& tensors);

}  // namespace ttnn::operations::experimental::indexer_fused

namespace ttnn::prim {

ttnn::operations::experimental::indexer_fused::IndexerFusedOutputs indexer_fused(
    const ttnn::operations::experimental::indexer_fused::IndexerFusedParams& params,
    const ttnn::operations::experimental::indexer_fused::IndexerFusedInputs& tensors);

}  // namespace ttnn::prim
