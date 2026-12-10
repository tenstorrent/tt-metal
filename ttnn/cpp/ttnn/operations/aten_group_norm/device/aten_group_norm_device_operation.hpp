// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_group_norm_device_operation_types.hpp"
#include "aten_group_norm_program_factory.hpp"

namespace ttnn::operations::aten_group_norm {

// On every launch: create_output_tensors, compute_program_hash, then on a hit validate_on_program_cache_hit and
// override_runtime_arguments, on a miss validate_on_program_cache_miss and create_mesh_workload (create_descriptor).
struct AtenGroupNormDeviceOperation {
    using operation_attributes_t = AtenGroupNormParams;
    using tensor_args_t = AtenGroupNormInputs;
    using spec_return_value_t = std::vector<std::optional<tt::tt_metal::TensorSpec>>;
    using tensor_return_value_t = std::vector<std::optional<Tensor>>;
    using program_factory_t = std::variant<AtenGroupNormMeshWorkloadFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes the support decision and the plan, and compute_program_hash checked the preallocated outputs.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    // The preallocated outputs: each must match the spec the op would allocate and share no memory with x,
    // weight or bias (in place is refused).
    static void validate_outputs(const operation_attributes_t&, const tensor_args_t&);
};

// SUPPORTED of aten_group_norm.py (dtype, layout; weight / bias of x's dtype): throws UnsupportedAxisValue; then the
// engine's own call check (a tile shape other than 32x32 on the channels_last engine): std::invalid_argument.
void check_support(const AtenGroupNormParams& attrs, const AtenGroupNormInputs& t);

}  // namespace ttnn::operations::aten_group_norm

namespace ttnn::prim {

std::vector<std::optional<Tensor>> aten_group_norm(
    const Tensor& input,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::vector<std::optional<Tensor>>& output_tensors,
    const ttnn::operations::aten_group_norm::AtenGroupNormParams& params);

}  // namespace ttnn::prim
