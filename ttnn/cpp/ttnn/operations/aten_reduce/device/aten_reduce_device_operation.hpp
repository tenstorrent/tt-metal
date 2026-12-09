// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_reduce_device_operation_types.hpp"
#include "aten_reduce_program_factory.hpp"

namespace ttnn::operations::aten_reduce {

// torch's reductions as one fused program. Every attribute is structural, so the default program key
// (the attributes plus the tensor specs) is exact: no compute_program_hash.
//
// Call order per launch: create_output_tensors, the key, then on a hit validate_on_program_cache_hit and the
// factory's override_runtime_arguments; on a miss validate_on_program_cache_miss and create_descriptor.
struct AtenReduceDeviceOperation {
    using operation_attributes_t = AtenReduceParams;
    using tensor_args_t = AtenReduceInputs;
    using spec_return_value_t = AtenReduceSpecs;
    using tensor_return_value_t = AtenReduceOutputs;
    using program_factory_t = std::variant<AtenReduceProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only the outputs' aliasing with x can differ between hits.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// SUPPORTED's layout axis (the one a call can miss): throws UnsupportedAxisValue. The entry calls it before launch.
void check_support(const Tensor& input);

// Whether op returns a values output / an indices output.
bool returns_values(ReduceOp op);
bool returns_indices(ReduceOp op);

}  // namespace ttnn::operations::aten_reduce

namespace ttnn::prim {

ttnn::operations::aten_reduce::AtenReduceOutputs aten_reduce(
    const Tensor& input,
    const std::optional<Tensor>& values_output,
    const std::optional<Tensor>& indices_output,
    const ttnn::operations::aten_reduce::AtenReduceParams& params);

}  // namespace ttnn::prim
