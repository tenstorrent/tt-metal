// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_conv2d_device_operation_types.hpp"
#include "aten_conv2d_program_factory.hpp"

namespace ttnn::operations::aten_conv2d {

// The conv program. The public entry checks the support contract and allocates the two NHWC scratch tensors before
// launching; the default key (every attribute + the tensor specs) fixes the whole program, so a hit only rewrites the
// buffer addresses (AtenConv2dProgramFactory::override_runtime_arguments).
struct AtenConv2dDeviceOperation {
    using operation_attributes_t = AtenConv2dParams;
    using tensor_args_t = AtenConv2dInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenConv2dProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The prepared weight's shape and the preallocated output.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // Both are fixed by the key (the weight's and the output's specs): nothing left to check.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The weight preparation program.
struct AtenConv2dPrepareWeightDeviceOperation {
    using operation_attributes_t = AtenConv2dPrepareWeightParams;
    using tensor_args_t = AtenConv2dPrepareWeightInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenConv2dPrepareWeightProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::aten_conv2d

namespace ttnn::prim {

Tensor aten_conv2d(
    const Tensor& x,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const Tensor& input_scratch,
    const Tensor& output_scratch,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_conv2d::AtenConv2dParams& params);

Tensor aten_conv2d_prepare_weight(
    const Tensor& weight, const ttnn::operations::aten_conv2d::AtenConv2dPrepareWeightParams& params);

}  // namespace ttnn::prim
