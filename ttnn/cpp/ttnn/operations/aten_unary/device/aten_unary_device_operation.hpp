// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_unary_device_operation_types.hpp"
#include "aten_unary_program_factory.hpp"

namespace ttnn::operations::aten_unary {

// y = f_op(x). Every attribute is structural, so the default program hash (attributes + tensor specs, the
// preallocated output's included) is the key; a hit only re-points x's and y's addresses.
struct AtenUnaryDeviceOperation {
    using operation_attributes_t = AtenUnaryParams;
    using tensor_args_t = AtenUnaryInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenUnaryProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only a preallocated output's device and its aliasing with x can differ on a hit.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python contract (_check_contract rows 1-5 as std::invalid_argument, then SUPPORTED["layout"] as
// UnsupportedAxisValue), in the Python's order. memory_config_given: the caller passed a memory_config.
void check_support(const AtenUnaryParams& attrs, bool memory_config_given, const AtenUnaryInputs& t);

}  // namespace ttnn::operations::aten_unary

namespace ttnn::prim {

Tensor aten_unary(
    const Tensor& input,
    const std::optional<Tensor>& output_tensor,
    const ttnn::operations::aten_unary::AtenUnaryParams& params);

}  // namespace ttnn::prim
