// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_cumsum_device_operation_types.hpp"
#include "aten_cumsum_program_factory.hpp"

namespace ttnn::operations::aten_cumsum {

// Inclusive scan (sum / product) of x along one dim. Every attribute is structural, so the default program hash
// (attributes + tensor specs) is the key; the planner's plan is a function of it (and of the device's grid, fixed
// per program cache).
//
// Call order: create_output_tensors, the key, then on a hit validate_on_program_cache_hit and the factory's
// override_runtime_arguments; on a miss validate_on_program_cache_miss and create_descriptor.
struct AtenCumsumDeviceOperation {
    using operation_attributes_t = AtenCumsumParams;
    using tensor_args_t = AtenCumsumInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenCumsumProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The support contract and the preallocated output.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes x's spec and the attributes; only the preallocated output's buffer can differ.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The support contract's gate (SUPPORTED): x's layout must be TILE, else UnsupportedAxisValue. The structural
// refusals (sharded x / output config) are std::invalid_argument as in the Python.
void check_support(const AtenCumsumParams& attrs, const AtenCumsumInputs& t);

}  // namespace ttnn::operations::aten_cumsum

namespace ttnn::prim {

Tensor aten_cumsum(
    const Tensor& x,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_cumsum::AtenCumsumParams& params);

}  // namespace ttnn::prim
