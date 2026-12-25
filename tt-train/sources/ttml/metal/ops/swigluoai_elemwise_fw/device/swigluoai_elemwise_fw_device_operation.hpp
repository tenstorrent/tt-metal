// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "metal/ttnn_all_includes.hpp"
#include "swigluoai_elemwise_fw_device_operation_types.hpp"
#include "swigluoai_elemwise_fw_program_factory.hpp"

namespace ttml::metal::ops::swigluoai_elemwise_fw::device {

struct SwigluoaiElemwiseFwDeviceOperation {
    using operation_attributes_t = ttml::metal::ops::swigluoai_elemwise_fw::device::SwigluoaiElemwiseFwParams;
    using tensor_args_t = ttml::metal::ops::swigluoai_elemwise_fw::device::SwigluoaiElemwiseFwInputs;
    using spec_return_value_t = ttml::metal::ops::swigluoai_elemwise_fw::device::spec_return_value_t;
    using tensor_return_value_t = ttml::metal::ops::swigluoai_elemwise_fw::device::tensor_return_value_t;
    using program_factory_t = std::variant<SwigluoaiElemwiseFwProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttml::metal::ops::swigluoai_elemwise_fw::device

namespace ttnn::prim {

ttml::metal::ops::swigluoai_elemwise_fw::device::SwigluoaiElemwiseFwDeviceOperation::tensor_return_value_t
ttml_swigluoai_elemwise_fw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    float alpha,
    float limit,
    const std::optional<ttnn::Tensor>& preallocated_output = std::nullopt);

}  // namespace ttnn::prim
