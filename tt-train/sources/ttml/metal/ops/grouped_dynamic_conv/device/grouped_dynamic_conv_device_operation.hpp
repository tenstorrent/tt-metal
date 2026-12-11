// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "grouped_dynamic_conv_device_operation_types.hpp"
#include "grouped_dynamic_conv_program_factory.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::grouped_dynamic_conv::device {

struct GroupedDynamicConvDeviceOperation {
    using operation_attributes_t = device::operation_attributes_t;
    using tensor_args_t = device::tensor_args_t;
    using spec_return_value_t = device::spec_return_value_t;
    using tensor_return_value_t = device::tensor_return_value_t;
    using program_factory_t = std::variant<GroupedDynamicConvProgramFactory>;

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttml::metal::ops::grouped_dynamic_conv::device

namespace ttnn::prim {

ttnn::Tensor ttml_grouped_dynamic_conv(
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    const ttnn::Tensor& constants,
    ttml::metal::ops::grouped_dynamic_conv::device::GroupedDynamicConvMode mode,
    uint32_t block_size,
    uint32_t group_size,
    const std::optional<ttnn::Tensor>& grad_output = std::nullopt);

}  // namespace ttnn::prim
