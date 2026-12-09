// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include "ttnn/device_operation.hpp"
#include "ttnn/operation.hpp"
#include "ttnn/types.hpp"
#include "aten_softmax_device_operation_types.hpp"
#include "aten_softmax_program_factory.hpp"

namespace ttnn::operations::aten_softmax {

// The softmax family as one program. Every attribute is structural, so the default key (attributes plus the
// input / output specs) is the cache key; a hit only rewrites the buffer addresses.
struct AtenSoftmaxDeviceOperation {
    using operation_attributes_t = AtenSoftmaxParams;
    using tensor_args_t = AtenSoftmaxInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<AtenSoftmaxProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    // The support contract, the preallocated output and the planner's asserts (L1 fit), once per program.
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    // An equal key passed the miss check; only the output's buffer (in place) can differ per call.
    static void validate_on_program_cache_hit(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

// SUPPORTED of aten_softmax.py (dtype, layout): throws UnsupportedAxisValue. EXCLUSIONS is empty.
void check_support(const AtenSoftmaxParams& attrs, const AtenSoftmaxInputs& t);

}  // namespace ttnn::operations::aten_softmax

namespace ttnn::prim {

Tensor aten_softmax(
    const Tensor& input,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_softmax::AtenSoftmaxParams& params);

}  // namespace ttnn::prim
