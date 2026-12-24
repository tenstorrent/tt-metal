// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "swiglu_elemwise_bw_device_operation.hpp"

#include "metal/common/tensor_validation.hpp"
#include "swiglu_elemwise_bw_program_factory.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::swiglu_elemwise_bw::device {

void SwigluElemwiseBwDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (args.activation.kind == GluActivationKind::SwigluOai) {
        check_swigluoai_constants(args.activation.alpha, args.activation.limit, "SwigluElemwiseBw");
    }

    check_device_tensor(tensor_args.gate, "SwigluElemwiseBw", "gate");
    check_device_tensor(tensor_args.up, "SwigluElemwiseBw", "up");
    check_device_tensor(tensor_args.dL_dh, "SwigluElemwiseBw", "dL_dh");
    check_default_tile(tensor_args.gate, "SwigluElemwiseBw", "gate");
    check_default_tile(tensor_args.up, "SwigluElemwiseBw", "up");
    check_default_tile(tensor_args.dL_dh, "SwigluElemwiseBw", "dL_dh");
    // The outputs take gate's logical shape with whole-tile padding, and the kernels walk gate's padded shape.
    check_tile_padding(tensor_args.gate, "SwigluElemwiseBw", "gate");
    check_same_device(tensor_args.up, tensor_args.gate, "SwigluElemwiseBw", "up", "gate");
    check_same_device(tensor_args.dL_dh, tensor_args.gate, "SwigluElemwiseBw", "dL_dh", "gate");

    const auto& expected_logical_shape = tensor_args.gate.logical_shape();
    const auto& expected_padded_shape = tensor_args.gate.padded_shape();
    TT_FATAL(
        tensor_args.up.logical_shape() == expected_logical_shape,
        "SwigluElemwiseBw: up logical shape {} does not match gate logical shape {}",
        tensor_args.up.logical_shape(),
        expected_logical_shape);
    TT_FATAL(
        tensor_args.dL_dh.logical_shape() == expected_logical_shape,
        "SwigluElemwiseBw: dL_dh logical shape {} does not match gate logical shape {}",
        tensor_args.dL_dh.logical_shape(),
        expected_logical_shape);
    TT_FATAL(
        tensor_args.up.padded_shape() == expected_padded_shape,
        "SwigluElemwiseBw: up padded shape {} does not match gate padded shape {}",
        tensor_args.up.padded_shape(),
        expected_padded_shape);
    TT_FATAL(
        tensor_args.dL_dh.padded_shape() == expected_padded_shape,
        "SwigluElemwiseBw: dL_dh padded shape {} does not match gate padded shape {}",
        tensor_args.dL_dh.padded_shape(),
        expected_padded_shape);

    if (tensor_args.preallocated_dgate.has_value()) {
        check_device_tensor(tensor_args.preallocated_dgate.value(), "SwigluElemwiseBw", "preallocated_dgate");
        check_default_tile(tensor_args.preallocated_dgate.value(), "SwigluElemwiseBw", "preallocated_dgate");
        check_same_device(
            tensor_args.preallocated_dgate.value(), tensor_args.gate, "SwigluElemwiseBw", "preallocated_dgate", "gate");
        const auto& prealloc = tensor_args.preallocated_dgate.value();
        TT_FATAL(
            prealloc.logical_shape() == expected_logical_shape,
            "SwigluElemwiseBw: preallocated_dgate logical shape {} does not match expected shape {}",
            prealloc.logical_shape(),
            expected_logical_shape);
        TT_FATAL(
            prealloc.padded_shape() == expected_padded_shape,
            "SwigluElemwiseBw: preallocated_dgate padded shape {} does not match expected shape {}",
            prealloc.padded_shape(),
            expected_padded_shape);
    }
    if (tensor_args.preallocated_dup.has_value()) {
        check_device_tensor(tensor_args.preallocated_dup.value(), "SwigluElemwiseBw", "preallocated_dup");
        check_default_tile(tensor_args.preallocated_dup.value(), "SwigluElemwiseBw", "preallocated_dup");
        check_same_device(
            tensor_args.preallocated_dup.value(), tensor_args.gate, "SwigluElemwiseBw", "preallocated_dup", "gate");
        const auto& prealloc = tensor_args.preallocated_dup.value();
        TT_FATAL(
            prealloc.logical_shape() == expected_logical_shape,
            "SwigluElemwiseBw: preallocated_dup logical shape {} does not match expected shape {}",
            prealloc.logical_shape(),
            expected_logical_shape);
        TT_FATAL(
            prealloc.padded_shape() == expected_padded_shape,
            "SwigluElemwiseBw: preallocated_dup padded shape {} does not match expected shape {}",
            prealloc.padded_shape(),
            expected_padded_shape);
    }
}

spec_return_value_t SwigluElemwiseBwDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    auto make_spec = [&](const std::optional<ttnn::Tensor>& prealloc) -> tt::tt_metal::TensorSpec {
        if (prealloc.has_value()) {
            return prealloc->tensor_spec();
        }
        return tt::tt_metal::TensorSpec(
            tensor_args.gate.logical_shape(),
            tt::tt_metal::TensorLayout(
                tensor_args.gate.dtype(), tt::tt_metal::Layout::TILE, tensor_args.gate.memory_config()));
    };

    return {make_spec(tensor_args.preallocated_dgate), make_spec(tensor_args.preallocated_dup)};
}

tensor_return_value_t SwigluElemwiseBwDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto specs = compute_output_specs(args, tensor_args);
    auto* const device = tensor_args.gate.device();

    return {
        tensor_args.preallocated_dgate.has_value() ? tensor_args.preallocated_dgate.value()
                                                   : ttnn::create_device_tensor(specs[0], device),
        tensor_args.preallocated_dup.has_value() ? tensor_args.preallocated_dup.value()
                                                 : ttnn::create_device_tensor(specs[1], device),
    };
}

// Hashes what the default key hashes (every attribute, the full spec of every tensor, which optional tensors are
// passed). It is custom only to skip the canonical key string the default key also builds on every dispatch.
ttsl::hash::hash_t SwigluElemwiseBwDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    return tt::tt_metal::operation::hash_operation<SwigluElemwiseBwDeviceOperation>(args, tensor_args);
}

}  // namespace ttml::metal::ops::swiglu_elemwise_bw::device

namespace ttnn::prim {

ttml::metal::ops::swiglu_elemwise_bw::device::SwigluElemwiseBwDeviceOperation::tensor_return_value_t
ttml_swiglu_elemwise_bw(
    const ttnn::Tensor& gate,
    const ttnn::Tensor& up,
    const ttnn::Tensor& dL_dh,
    const ttml::metal::GluActivation& activation,
    const std::optional<ttnn::Tensor>& preallocated_dgate,
    const std::optional<ttnn::Tensor>& preallocated_dup) {
    using Op = ttml::metal::ops::swiglu_elemwise_bw::device::SwigluElemwiseBwDeviceOperation;

    const auto tensor_args = Op::tensor_args_t{
        .gate = gate,
        .up = up,
        .dL_dh = dL_dh,
        .preallocated_dgate = preallocated_dgate,
        .preallocated_dup = preallocated_dup,
    };

    // SiLU reads neither constant: its attributes stay at the defaults, so it keeps one program.
    const auto attributes = activation.kind == ttml::metal::GluActivationKind::SwigluOai
                                ? Op::operation_attributes_t{.activation = activation}
                                : Op::operation_attributes_t{};
    return ttnn::device_operation::launch<Op>(attributes, tensor_args);
}

}  // namespace ttnn::prim
