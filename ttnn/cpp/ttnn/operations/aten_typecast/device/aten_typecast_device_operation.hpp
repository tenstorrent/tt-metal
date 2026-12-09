// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string_view>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_typecast_device_operation_types.hpp"
#include "aten_typecast_program_factory.hpp"

namespace ttnn::operations::aten_typecast {

// Every attribute is structural, so the default key (attributes + tensor specs, the optional output's included)
// is the cache key.
struct AtenTypecastDeviceOperation {
    using operation_attributes_t = AtenTypecastParams;
    using tensor_args_t = AtenTypecastInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenTypecastProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // The key fixes every spec; only a given output's device and whether it aliases x can differ on a hit.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// The Python validate(): ValueError (std::invalid_argument) for an unknown src / dst or a wrong holder, then
// UnsupportedAxisValue for a non-TILE layout. Called by the public entry before the output is allocated.
void check_support(const Tensor& x, std::string_view src, std::string_view dst);

}  // namespace ttnn::operations::aten_typecast

namespace ttnn::prim {

Tensor aten_typecast(
    const Tensor& x,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_typecast::AtenTypecastParams& params);

}  // namespace ttnn::prim
