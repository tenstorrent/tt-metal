// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "swigluoai_elemwise_fw_device_operation.hpp"

#include <cmath>

#include "metal/common/tensor_validation.hpp"
#include "swigluoai_elemwise_fw_program_factory.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::swigluoai_elemwise_fw::device {

namespace {
constexpr std::string_view kOp = "SwigluoaiElemwiseFw";
}  // namespace

void SwigluoaiElemwiseFwDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    TT_FATAL(std::isfinite(args.alpha) && args.alpha > 0.0F, "{}: alpha must be positive. Got: {}", kOp, args.alpha);
    TT_FATAL(std::isfinite(args.limit) && args.limit > 0.0F, "{}: limit must be positive. Got: {}", kOp, args.limit);

    const auto& gate = tensor_args.gate;
    const auto& up = tensor_args.up;
    check_device_tensor(gate, kOp, "gate");
    check_tile_padding(gate, kOp, "gate");
    check_device_tensor(up, kOp, "up");
    check_same_device(up, gate, kOp, "up", "gate");
    check_shape(up, kOp, "up", gate.logical_shape());

    if (tensor_args.preallocated_output.has_value()) {
        const auto& out = *tensor_args.preallocated_output;
        check_device_tensor(out, kOp, "preallocated_output");
        check_same_device(out, gate, kOp, "preallocated_output", "gate");
        check_shape(out, kOp, "preallocated_output", gate.logical_shape());
    }
}

spec_return_value_t SwigluoaiElemwiseFwDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }
    const auto& gate = tensor_args.gate;
    return tt::tt_metal::TensorSpec(
        gate.logical_shape(),
        tt::tt_metal::TensorLayout(gate.dtype(), tt::tt_metal::Layout::TILE, gate.memory_config()));
}

tensor_return_value_t SwigluoaiElemwiseFwDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }
    return ttnn::create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.gate.device());
}

// Hashes what the default key hashes (every attribute, the full spec of every tensor, which optional tensors are
// passed). It is custom only to skip the canonical key string the default key also builds on every dispatch.
ttsl::hash::hash_t SwigluoaiElemwiseFwDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return tt::tt_metal::operation::hash_operation<SwigluoaiElemwiseFwDeviceOperation>(args, tensor_args);
}

}  // namespace ttml::metal::ops::swigluoai_elemwise_fw::device

namespace ttnn::prim {

ttml::metal::ops::swigluoai_elemwise_fw::device::SwigluoaiElemwiseFwDeviceOperation::tensor_return_value_t
ttml_swigluoai_elemwise_fw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    const float alpha,
    const float limit,
    const std::optional<ttnn::Tensor>& preallocated_output) {
    using Op = ttml::metal::ops::swigluoai_elemwise_fw::device::SwigluoaiElemwiseFwDeviceOperation;

    const auto tensor_args = Op::tensor_args_t{
        .gate = gate,
        .up = up,
        .preallocated_output = preallocated_output,
    };

    return ttnn::device_operation::launch<Op>(Op::operation_attributes_t{.alpha = alpha, .limit = limit}, tensor_args);
}

}  // namespace ttnn::prim
