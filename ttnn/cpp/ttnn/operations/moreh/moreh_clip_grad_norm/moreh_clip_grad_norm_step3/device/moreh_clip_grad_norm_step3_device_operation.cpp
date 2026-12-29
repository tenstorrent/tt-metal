// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moreh_clip_grad_norm_step3_device_operation.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/operations/moreh/moreh_helper_functions.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::moreh::moreh_clip_grad_norm_step3 {

void MorehClipGradNormStep3Operation::validate_inputs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    auto input_tensors = tensor_args.inputs;
    const auto input_buffer_type = input_tensors.at(0).memory_config().buffer_type();
    for (const auto& input : input_tensors) {
        ttnn::operations::check_tensor(input, "moreh_clip_grad_norm_step3", "input");
        // The kernels read every gradient with inputs.at(0)'s accessor layout.
        TT_FATAL(
            !input.memory_config().is_sharded() && input.memory_config().buffer_type() == input_buffer_type,
            "moreh_clip_grad_norm_step3: every input must be interleaved in the first input's buffer type ({}), got {}",
            input_buffer_type,
            input.memory_config());
    }

    ttnn::operations::check_tensor(tensor_args.clip_coef_clamped, "moreh_clip_grad_norm_step3", "clip_coef_clamped");
}

void MorehClipGradNormStep3Operation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_inputs(operation_attributes, tensor_args);
}

// No output
MorehClipGradNormStep3Operation::spec_return_value_t MorehClipGradNormStep3Operation::compute_output_specs(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    std::vector<tt::tt_metal::TensorSpec> output_specs;
    output_specs.reserve(tensor_args.inputs.size());
    for (const auto& input : tensor_args.inputs) {
        output_specs.push_back(input.tensor_spec());
    }
    return output_specs;
}

// The outputs are the inputs, scaled in place, so each keeps its own topology. Without this, every output would be
// relabelled with the placements merged from all the inputs, e.g. a dim-2 shard scaled alongside a dim-3 shard.
MorehClipGradNormStep3Operation::topology_return_value_t MorehClipGradNormStep3Operation::compute_output_topologies(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    topology_return_value_t output_topologies;
    output_topologies.reserve(tensor_args.inputs.size());
    for (const auto& input : tensor_args.inputs) {
        output_topologies.push_back(input.tensor_topology());
    }
    return output_topologies;
}

// No output
MorehClipGradNormStep3Operation::tensor_return_value_t MorehClipGradNormStep3Operation::create_output_tensors(
    const operation_attributes_t& /*operation_attributes*/, const tensor_args_t& tensor_args) {
    return tensor_args.inputs;
};
}  // namespace ttnn::operations::moreh::moreh_clip_grad_norm_step3

namespace ttnn::prim {
ttnn::operations::moreh::moreh_clip_grad_norm_step3::MorehClipGradNormStep3Operation::tensor_return_value_t
moreh_clip_grad_norm_step3(
    const std::vector<Tensor>& inputs,
    const Tensor& clip_coef_clamped,
    const std::optional<MemoryConfig>& memory_config,
    ttnn::DeviceComputeKernelConfig compute_kernel_config) {
    using OperationType = ttnn::operations::moreh::moreh_clip_grad_norm_step3::MorehClipGradNormStep3Operation;
    auto operation_attributes = OperationType::operation_attributes_t{
        memory_config.value_or(inputs.at(0).memory_config()), compute_kernel_config};
    auto tensor_args = OperationType::tensor_args_t{inputs, clip_coef_clamped};
    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}
}  // namespace ttnn::prim
