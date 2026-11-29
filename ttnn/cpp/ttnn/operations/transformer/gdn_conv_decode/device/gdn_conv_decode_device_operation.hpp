// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include "ttnn/tensor/tensor.hpp"

#include "gdn_conv_decode_device_operation_types.hpp"
#include "gdn_conv_decode_program_factory.hpp"

namespace ttnn::prim {

// Returns the conv output; the window taps are updated in place.
struct GdnConvDecodeDeviceOperation {
    using operation_attributes_t = GdnConvDecodeParams;
    using tensor_args_t = GdnConvDecodeInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<GdnConvDecodeProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);
    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

Tensor gdn_conv_decode(
    const Tensor& x,
    const std::vector<Tensor>& window,
    const std::vector<Tensor>& weights,
    const std::optional<Tensor>& mask,
    const tt::tt_metal::MemoryConfig& output_mem_config);

}  // namespace ttnn::prim
