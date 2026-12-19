// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "grad_pow_sum_device_operation.hpp"

#include "clip_grad_norm_common.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::clip_grad_norm::device {

void GradPowSumDeviceOperation::validate_on_program_cache_miss(
    const GradPowSumAttributes& args, const GradPowSumTensorArgs& tensor_args) {
    TT_FATAL(!tensor_args.grads.empty(), "GradPowSum: no gradients");
    check_grads(tensor_args.grads, "GradPowSum");
    check_p(args.p, "GradPowSum");
}

GradPowSumSpecReturn GradPowSumDeviceOperation::compute_output_specs(
    const GradPowSumAttributes& /*args*/, const GradPowSumTensorArgs& tensor_args) {
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({1U, 1U, 1U, 1U}),
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, tensor_args.grads.front().memory_config()));
}

GradPowSumTensorReturn GradPowSumDeviceOperation::create_output_tensors(
    const GradPowSumAttributes& args, const GradPowSumTensorArgs& tensor_args) {
    return ttnn::create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.grads.front().device());
}

}  // namespace ttml::metal::ops::clip_grad_norm::device

namespace ttnn::prim {

ttml::metal::ops::clip_grad_norm::device::GradPowSumTensorReturn ttml_grad_pow_sum(
    const std::vector<ttnn::Tensor>& grads, float p) {
    using OperationType = ttml::metal::ops::clip_grad_norm::device::GradPowSumDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{.p = p}, OperationType::tensor_args_t{.grads = grads});
}

}  // namespace ttnn::prim
