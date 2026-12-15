// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_clip_grad_norm_step1_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step1 {

void MorehClipGradNormStep1Operation::validate_inputs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    auto input_tensors = tensor_args.inputs;
    const auto input_buffer_type = input_tensors.at(0).memory_config().buffer_type();
    for (const auto& input : input_tensors) {
        ttnn::operations::check_tensor(input, "moreh_clip_grad_norm_step1", "input");
        // The kernels read every gradient with inputs.at(0)'s accessor layout.
        TT_FATAL(
            !input.memory_config().is_sharded() && input.memory_config().buffer_type() == input_buffer_type,
            "moreh_clip_grad_norm_step1: every input must be interleaved in the first input's buffer type ({}), got {}",
            input_buffer_type,
            input.memory_config());
    }

    const auto& tmp_pow_sum = tensor_args.tmp_pow_sum;
    ttnn::operations::check_tensor(
        tmp_pow_sum, "moreh_clip_grad_norm_step1", "tmp_pow_sum", {DataType::BFLOAT16, DataType::FLOAT32});
    // Without fp32 dest accumulation the kernel never reconfigures data formats, so all its CBs share one.
    TT_FATAL(
        get_fp32_dest_acc_en(operation_attributes.compute_kernel_config) ||
            tmp_pow_sum.dtype() == input_tensors.at(0).dtype(),
        "moreh_clip_grad_norm_step1: tmp_pow_sum ({}) must match the inputs' dtype ({}) unless fp32_dest_acc_en is "
        "set",
        tmp_pow_sum.dtype(),
        input_tensors.at(0).dtype());
}

void MorehClipGradNormStep1Operation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_inputs(operation_attributes, tensor_args);
}

MorehClipGradNormStep1Operation::spec_return_value_t MorehClipGradNormStep1Operation::compute_output_specs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    return tensor_args.tmp_pow_sum.tensor_spec();
}

MorehClipGradNormStep1Operation::tensor_return_value_t MorehClipGradNormStep1Operation::create_output_tensors(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    return tensor_args.tmp_pow_sum;
}

}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step1

namespace ttnn::prim {
ttnn::operations::moreh::moreh_clip_grad_norm_step1::MorehClipGradNormStep1Operation::tensor_return_value_t
moreh_clip_grad_norm_step1(
    const std::vector<Tensor>& inputs,
    float norm_type,
    uint32_t tile_offset_of_tmp_pow_sum,
    const Tensor& tmp_pow_sum,
    const std::optional<MemoryConfig>& memory_config,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config) {
    using OperationType = ttnn::operations::moreh::moreh_clip_grad_norm_step1::MorehClipGradNormStep1Operation;
    auto operation_attributes = OperationType::operation_attributes_t{
        norm_type,
        tile_offset_of_tmp_pow_sum,
        memory_config.value_or(inputs.at(0).memory_config()),
        compute_kernel_config};
    auto tensor_args = OperationType::tensor_args_t{inputs, tmp_pow_sum};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}
}  // namespace ttnn::prim
