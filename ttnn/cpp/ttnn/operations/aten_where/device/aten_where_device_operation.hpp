// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_where_device_operation_types.hpp"
#include "aten_where_program_factory.hpp"

namespace ttnn::operations::aten_where {

// Call order (ttnn/api/ttnn/device_operation.hpp): create_output_tensors, compute_program_hash, then on a hit
// validate_on_program_cache_hit + the factory's override_runtime_arguments, on a miss
// validate_on_program_cache_miss + create_descriptor. The public entry checks the contract before launching.
struct AtenWhereDeviceOperation {
    using operation_attributes_t = AtenWhereParams;
    using tensor_args_t = AtenWhereInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenWhereProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; a hit re-checks only the preallocated output (its aliasing varies per call).
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The logical shape of a tensor as integers, outermost first.
std::vector<uint32_t> where_dims(const Tensor& t);

// torch's broadcast shape of the given shapes; std::invalid_argument when they do not broadcast.
std::vector<uint32_t> where_broadcast_shape(const std::vector<std::vector<uint32_t>>& shapes);

}  // namespace ttnn::operations::aten_where

namespace ttnn::prim {

Tensor aten_where(
    const Tensor& cond,
    const std::optional<Tensor>& a,
    const std::optional<Tensor>& b,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_where::AtenWhereParams& params);

}  // namespace ttnn::prim
