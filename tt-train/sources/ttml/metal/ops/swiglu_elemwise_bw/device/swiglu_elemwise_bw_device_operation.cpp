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

    check_device_tensor(tensor_args.linear1, "SwigluElemwiseBw", "linear1");
    check_device_tensor(tensor_args.gate, "SwigluElemwiseBw", "gate");
    check_device_tensor(tensor_args.dL_dprod, "SwigluElemwiseBw", "dL_dprod");
    check_default_tile(tensor_args.linear1, "SwigluElemwiseBw", "linear1");
    check_default_tile(tensor_args.gate, "SwigluElemwiseBw", "gate");
    check_default_tile(tensor_args.dL_dprod, "SwigluElemwiseBw", "dL_dprod");
    // The outputs take linear1's logical shape with whole-tile padding, and the kernels walk linear1's padded shape.
    check_tile_padding(tensor_args.linear1, "SwigluElemwiseBw", "linear1");
    check_same_device(tensor_args.gate, tensor_args.linear1, "SwigluElemwiseBw", "gate", "linear1");
    check_same_device(tensor_args.dL_dprod, tensor_args.linear1, "SwigluElemwiseBw", "dL_dprod", "linear1");

    const auto& expected_logical_shape = tensor_args.linear1.logical_shape();
    const auto& expected_padded_shape = tensor_args.linear1.padded_shape();
    TT_FATAL(
        tensor_args.gate.logical_shape() == expected_logical_shape,
        "SwigluElemwiseBw: gate logical shape {} does not match linear1 logical shape {}",
        tensor_args.gate.logical_shape(),
        expected_logical_shape);
    TT_FATAL(
        tensor_args.dL_dprod.logical_shape() == expected_logical_shape,
        "SwigluElemwiseBw: dL_dprod logical shape {} does not match linear1 logical shape {}",
        tensor_args.dL_dprod.logical_shape(),
        expected_logical_shape);
    TT_FATAL(
        tensor_args.gate.padded_shape() == expected_padded_shape,
        "SwigluElemwiseBw: gate padded shape {} does not match linear1 padded shape {}",
        tensor_args.gate.padded_shape(),
        expected_padded_shape);
    TT_FATAL(
        tensor_args.dL_dprod.padded_shape() == expected_padded_shape,
        "SwigluElemwiseBw: dL_dprod padded shape {} does not match linear1 padded shape {}",
        tensor_args.dL_dprod.padded_shape(),
        expected_padded_shape);

    if (tensor_args.preallocated_dL_dlinear1.has_value()) {
        check_device_tensor(
            tensor_args.preallocated_dL_dlinear1.value(), "SwigluElemwiseBw", "preallocated_dL_dlinear1");
        check_default_tile(
            tensor_args.preallocated_dL_dlinear1.value(), "SwigluElemwiseBw", "preallocated_dL_dlinear1");
        check_same_device(
            tensor_args.preallocated_dL_dlinear1.value(),
            tensor_args.linear1,
            "SwigluElemwiseBw",
            "preallocated_dL_dlinear1",
            "linear1");
        const auto& prealloc = tensor_args.preallocated_dL_dlinear1.value();
        TT_FATAL(
            prealloc.logical_shape() == expected_logical_shape,
            "SwigluElemwiseBw: preallocated_dL_dlinear1 logical shape {} does not match expected shape {}",
            prealloc.logical_shape(),
            expected_logical_shape);
        TT_FATAL(
            prealloc.padded_shape() == expected_padded_shape,
            "SwigluElemwiseBw: preallocated_dL_dlinear1 padded shape {} does not match expected shape {}",
            prealloc.padded_shape(),
            expected_padded_shape);
    }
    if (tensor_args.preallocated_dL_dgate.has_value()) {
        check_device_tensor(tensor_args.preallocated_dL_dgate.value(), "SwigluElemwiseBw", "preallocated_dL_dgate");
        check_default_tile(tensor_args.preallocated_dL_dgate.value(), "SwigluElemwiseBw", "preallocated_dL_dgate");
        check_same_device(
            tensor_args.preallocated_dL_dgate.value(),
            tensor_args.linear1,
            "SwigluElemwiseBw",
            "preallocated_dL_dgate",
            "linear1");
        const auto& prealloc = tensor_args.preallocated_dL_dgate.value();
        TT_FATAL(
            prealloc.logical_shape() == expected_logical_shape,
            "SwigluElemwiseBw: preallocated_dL_dgate logical shape {} does not match expected shape {}",
            prealloc.logical_shape(),
            expected_logical_shape);
        TT_FATAL(
            prealloc.padded_shape() == expected_padded_shape,
            "SwigluElemwiseBw: preallocated_dL_dgate padded shape {} does not match expected shape {}",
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
            tensor_args.linear1.logical_shape(),
            tt::tt_metal::TensorLayout(
                tensor_args.linear1.dtype(), tt::tt_metal::Layout::TILE, tensor_args.linear1.memory_config()));
    };

    return {make_spec(tensor_args.preallocated_dL_dlinear1), make_spec(tensor_args.preallocated_dL_dgate)};
}

tensor_return_value_t SwigluElemwiseBwDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    const auto specs = compute_output_specs(args, tensor_args);
    auto* const device = tensor_args.linear1.device();

    return {
        tensor_args.preallocated_dL_dlinear1.has_value() ? tensor_args.preallocated_dL_dlinear1.value()
                                                         : ttnn::create_device_tensor(specs[0], device),
        tensor_args.preallocated_dL_dgate.has_value() ? tensor_args.preallocated_dL_dgate.value()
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
    const ttnn::Tensor& linear1,
    const ttnn::Tensor& gate,
    const ttnn::Tensor& dL_dprod,
    const ttml::metal::GluActivation& activation,
    const std::optional<ttnn::Tensor>& preallocated_dL_dlinear1,
    const std::optional<ttnn::Tensor>& preallocated_dL_dgate) {
    using Op = ttml::metal::ops::swiglu_elemwise_bw::device::SwigluElemwiseBwDeviceOperation;

    const auto tensor_args = Op::tensor_args_t{
        .linear1 = linear1,
        .gate = gate,
        .dL_dprod = dL_dprod,
        .preallocated_dL_dlinear1 = preallocated_dL_dlinear1,
        .preallocated_dL_dgate = preallocated_dL_dgate,
    };

    // SiLU reads neither constant: its attributes stay at the defaults, so it keeps one program.
    const auto attributes = activation.kind == ttml::metal::GluActivationKind::SwigluOai
                                ? Op::operation_attributes_t{.activation = activation}
                                : Op::operation_attributes_t{};
    return ttnn::device_operation::launch<Op>(attributes, tensor_args);
}

}  // namespace ttnn::prim
