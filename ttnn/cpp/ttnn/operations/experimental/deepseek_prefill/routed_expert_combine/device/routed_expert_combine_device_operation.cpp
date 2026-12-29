// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_expert_combine_device_operation.hpp"

#include "ttnn/operations/experimental/deepseek_prefill/combine/device/combine_device_operation.hpp"
#include "ttnn/operations/experimental/deepseek_prefill/unified_routed_expert_ffn/device/unified_routed_expert_ffn_device_operation.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine {

using combine::CombineDeviceOperation;
using unified_routed_expert_ffn::UnifiedRoutedExpertFfnDeviceOperation;

void RoutedExpertCombineDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    UnifiedRoutedExpertFfnDeviceOperation::validate_on_program_cache_miss(
        operation_attributes.experts, tensor_args.experts);
    CombineDeviceOperation::validate_on_program_cache_miss(operation_attributes.combine, combine_inputs(tensor_args));
}

void RoutedExpertCombineDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    UnifiedRoutedExpertFfnDeviceOperation::validate_on_program_cache_hit(
        operation_attributes.experts, tensor_args.experts);
    CombineDeviceOperation::validate_on_program_cache_hit(operation_attributes.combine, combine_inputs(tensor_args));
}

RoutedExpertCombineDeviceOperation::spec_return_value_t RoutedExpertCombineDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return CombineDeviceOperation::compute_output_specs(operation_attributes.combine, combine_inputs(tensor_args));
}

RoutedExpertCombineDeviceOperation::tensor_return_value_t RoutedExpertCombineDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return CombineDeviceOperation::create_output_tensors(operation_attributes.combine, combine_inputs(tensor_args));
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::routed_expert_combine

namespace ttnn::prim {

ttnn::Tensor routed_expert_combine(
    const ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::RoutedExpertCombineParams& params,
    const ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::RoutedExpertCombineInputs& inputs) {
    return ttnn::device_operation::launch<
        ttnn::operations::experimental::deepseek_prefill::routed_expert_combine::RoutedExpertCombineDeviceOperation>(
        params, inputs);
}

}  // namespace ttnn::prim
