// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_binary_device_operation_types.hpp"
#include "aten_binary_program_factory.hpp"

namespace ttnn::operations::aten_binary {

// out = a op b (a + alpha*b / a - alpha*b / a*b / a/b), b broadcast to a natively in one program.
//
// Framework call order: create_output_tensors, compute_program_hash, then on a hit
// validate_on_program_cache_hit + override_runtime_arguments, on a miss validate_on_program_cache_miss +
// create_descriptor.
struct AtenBinaryDeviceOperation {
    using operation_attributes_t = AtenBinaryParams;
    using tensor_args_t = AtenBinaryInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenBinaryProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec and the entry re-checks the contract per call: only the output's device is left.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The support contract (SUPPORTED and the placement refusals of aten_binary.py validate()): throws
// UnsupportedAxisValue. Called by the public entry before the output is allocated.
void check_support(const AtenBinaryParams& attrs, const AtenBinaryInputs& t);

}  // namespace ttnn::operations::aten_binary

namespace ttnn::prim {

Tensor aten_binary(
    const Tensor& a,
    const std::optional<Tensor>& b,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_binary::AtenBinaryParams& params);

}  // namespace ttnn::prim
