// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "matmul_reduce_scatter_device_operation_types.hpp"
#include "matmul_reduce_scatter_program_factory.hpp"

namespace ttnn::operations::matmul_reduce_scatter {

// Fused row-parallel linear: every chip multiplies its K-slice, the group along cluster_axis sums the G partials and
// each chip keeps its 1/G block of rows (scatter_dim -2) or columns (scatter_dim -1).
//
// Framework call order: create_output_tensors, compute_program_hash, then on a hit validate_on_program_cache_hit and
// the factory's override_runtime_arguments, on a miss validate_on_program_cache_miss, select_program_factory and
// create_descriptor. The public entry checks the support contract and a given output before anything is allocated.
struct MatmulReduceScatterDeviceOperation {
    using operation_attributes_t = MatmulReduceScatterParams;
    using tensor_args_t = MatmulReduceScatterInputs;
    using spec_return_value_t = MatmulReduceScatterSpecs;
    using tensor_return_value_t = MatmulReduceScatterOutputs;
    using program_factory_t = std::variant<PieceMeshWorkloadFactory, StripMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every attribute and the input specs; only the preallocated outputs are checked again.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// SUPPORTED of ttnn/ttnn/operations/matmul_reduce_scatter/matmul_reduce_scatter.py: throws UnsupportedAxisValue.
// attrs.num_links is the caller's value, or the discovered one when the caller gave none.
void check_support(const MatmulReduceScatterParams& attrs, const Tensor& input_tensor, const Tensor& weight);

// The preallocated outputs: count, spec (field by field) and no shared memory with an input. TT_FATAL naming
// output_tensor.
void check_output_tensors(const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t);

// Whether the call runs the strip program (the Python's _strip_call rule and a strip plan).
// The strip plan when the call takes the strip path, else null.
std::shared_ptr<const planner::StripPlan> strip_path_plan(
    const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t);
bool uses_strip_path(const MatmulReduceScatterParams& attrs, const MatmulReduceScatterInputs& t);

}  // namespace ttnn::operations::matmul_reduce_scatter

namespace ttnn::prim {

std::vector<Tensor> matmul_reduce_scatter(
    const Tensor& input_tensor,
    const Tensor& weight,
    const std::vector<std::optional<Tensor>>& output_tensors,
    const std::optional<Tensor>& landing,
    const ttnn::operations::matmul_reduce_scatter::MatmulReduceScatterParams& params);

}  // namespace ttnn::prim
