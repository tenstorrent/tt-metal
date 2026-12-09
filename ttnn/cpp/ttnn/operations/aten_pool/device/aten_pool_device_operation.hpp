// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>
#include <vector>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_pool_device_operation_types.hpp"
#include "aten_pool_program_factory.hpp"

namespace ttnn::operations::aten_pool {

// Hook order (ttnn/api/ttnn/device_operation.hpp): create_output_tensors, the default program key (every
// attribute + the tensor specs, preallocated outputs included), then on a hit validate_on_program_cache_hit and
// override_runtime_arguments, on a miss validate_on_program_cache_miss and create_descriptor.
struct AtenPoolDeviceOperation {
    using operation_attributes_t = AtenPoolParams;
    using tensor_args_t = AtenPoolInputs;
    using spec_return_value_t = std::vector<tt::tt_metal::TensorSpec>;
    using tensor_return_value_t = std::vector<Tensor>;
    using program_factory_t = std::variant<AtenPoolProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The preallocated outputs' specs and the plan (FootprintDoesNotFit), once per cached program.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec and the plan; only where the given outputs lie (against x, each other) can differ.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The support contract's reachable refusal (SUPPORTED["layout"]): throws UnsupportedAxisValue.
void check_support(const Tensor& x);

}  // namespace ttnn::operations::aten_pool

namespace ttnn::prim {

std::vector<Tensor> aten_pool(
    const Tensor& x,
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& output_indices,
    const ttnn::operations::aten_pool::AtenPoolParams& params);

}  // namespace ttnn::prim
