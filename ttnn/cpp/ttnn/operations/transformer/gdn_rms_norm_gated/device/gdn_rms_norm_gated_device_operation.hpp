// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/tensor/tensor.hpp"

#include "gdn_rms_norm_gated_device_operation_types.hpp"
#include "gdn_rms_norm_gated_program_factory.hpp"

namespace ttnn::prim {

// Returns rms_norm(o) * weight * sigmoid(z), laid out as z.
struct GdnRmsNormGatedDeviceOperation {
    using operation_attributes_t = GdnRmsNormGatedParams;
    using tensor_args_t = GdnRmsNormGatedInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GdnRmsNormGatedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

Tensor gdn_rms_norm_gated(
    const Tensor& o,
    const Tensor& z,
    const Tensor& weight,
    float eps,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::prim
