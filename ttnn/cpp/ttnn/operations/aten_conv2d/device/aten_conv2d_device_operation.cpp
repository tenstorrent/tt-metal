// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d_device_operation.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>

#include <fmt/format.h>

#include <tt-metalium/constants.hpp>

#include "aten_conv2d_planner.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_conv2d {

using namespace tt::tt_metal;

namespace {

// torch's output extent of one spatial dim (validated >= 1 by the entry).
uint32_t conv_output_extent(uint32_t size, uint32_t k, uint32_t s, uint32_t p, uint32_t d) {
    const int64_t num = int64_t{size} + (2 * int64_t{p}) - (int64_t{d} * (int64_t{k} - 1)) - 1;
    return static_cast<uint32_t>((num / int64_t{s}) + 1);
}

}  // namespace

// ---------------------------------------------------------------------------------------------------
// The conv
// ---------------------------------------------------------------------------------------------------

AtenConv2dDeviceOperation::program_factory_t AtenConv2dDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenConv2dProgramFactory{};
}

void AtenConv2dDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The prepared weight must have the layout this call's geometry reads (aten_conv2d_device.build_nchw_program).
    const detail::ConvGeometry g = detail::weight_geometry(
        attrs.out_channels, attrs.in_channels_per_group, attrs.kernel_size, attrs.groups, t.x.dtype());
    const std::array<uint32_t, 4> expected = detail::prepared_weight_shape(g);
    const auto& padded = t.weight.padded_shape();
    const bool match = padded.rank() == 4 && padded[0] == expected[0] && padded[1] == expected[1] &&
                       padded[2] == expected[2] && padded[3] == expected[3];
    if (!match) {
        throw std::invalid_argument(fmt::format(
            "aten_conv2d: prepared weight shape {} != [{}, {}, {}, {}]",
            padded,
            expected[0],
            expected[1],
            expected[2],
            expected[3]));
    }

    if (!t.output.has_value()) {
        return;
    }
    // A preallocated output must be exactly the tensor the op would allocate. In place is allowed: every core reads
    // x only in phase A, and the output is written only in phase C, after two grid barriers.
    const Tensor& out = *t.output;
    const TensorSpec spec = compute_output_specs(attrs, t);
    TT_FATAL(out.device() == t.x.device(), "aten_conv2d: output_tensor must be on x's device");
    TT_FATAL(
        out.logical_shape() == spec.logical_shape(),
        "aten_conv2d: output_tensor shape {} does not match {}",
        out.logical_shape(),
        spec.logical_shape());
    TT_FATAL(
        out.dtype() == spec.data_type(),
        "aten_conv2d: output_tensor dtype {} does not match {}",
        out.dtype(),
        spec.data_type());
    TT_FATAL(
        out.layout() == spec.layout(),
        "aten_conv2d: output_tensor layout {} does not match {}",
        out.layout(),
        spec.layout());
    TT_FATAL(
        out.memory_config() == spec.memory_config(),
        "aten_conv2d: output_tensor memory_config {} does not match {}",
        out.memory_config(),
        spec.memory_config());
    TT_FATAL(
        out.tensor_spec() == spec, "aten_conv2d: output_tensor spec {} does not match {}", out.tensor_spec(), spec);
}

void AtenConv2dDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {}

AtenConv2dDeviceOperation::spec_return_value_t AtenConv2dDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& xs = t.x.logical_shape();
    const uint32_t h_out =
        conv_output_extent(xs[2], attrs.kernel_size[0], attrs.stride[0], attrs.padding[0], attrs.dilation[0]);
    const uint32_t w_out =
        conv_output_extent(xs[3], attrs.kernel_size[1], attrs.stride[1], attrs.padding[1], attrs.dilation[1]);
    return TensorSpec(
        ttnn::Shape({xs[0], attrs.out_channels, h_out, w_out}),
        TensorLayout(t.x.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenConv2dDeviceOperation::tensor_return_value_t AtenConv2dDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        return *t.output;
    }
    return create_device_tensor(compute_output_specs(attrs, t), t.x.device());
}

// ---------------------------------------------------------------------------------------------------
// The weight preparation
// ---------------------------------------------------------------------------------------------------

AtenConv2dPrepareWeightDeviceOperation::program_factory_t
AtenConv2dPrepareWeightDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenConv2dPrepareWeightProgramFactory{};
}

void AtenConv2dPrepareWeightDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    // The public entry checked the whole contract (aten_conv2d_prepare_weight); the staging fit is the solve's.
}

AtenConv2dPrepareWeightDeviceOperation::spec_return_value_t
AtenConv2dPrepareWeightDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const detail::ConvGeometry g = detail::weight_geometry(
        attrs.out_channels, attrs.in_channels_per_group, attrs.kernel_size, attrs.groups, t.weight.dtype());
    const std::array<uint32_t, 4> shape = detail::prepared_weight_shape(g);
    return TensorSpec(
        ttnn::Shape({shape[0], shape[1], shape[2], shape[3]}),
        TensorLayout(t.weight.dtype(), PageConfig(Layout::TILE), ttnn::DRAM_MEMORY_CONFIG));
}

AtenConv2dPrepareWeightDeviceOperation::tensor_return_value_t
AtenConv2dPrepareWeightDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(attrs, t), t.weight.device());
}

}  // namespace ttnn::operations::aten_conv2d

namespace ttnn::prim {

Tensor aten_conv2d(
    const Tensor& x,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const Tensor& input_scratch,
    const Tensor& output_scratch,
    const std::optional<Tensor>& output,
    const ttnn::operations::aten_conv2d::AtenConv2dParams& params) {
    using OperationType = ttnn::operations::aten_conv2d::AtenConv2dDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{
            .x = x,
            .weight = weight,
            .bias = bias,
            .input_scratch = input_scratch,
            .output_scratch = output_scratch,
            .output = output});
}

Tensor aten_conv2d_prepare_weight(
    const Tensor& weight, const ttnn::operations::aten_conv2d::AtenConv2dPrepareWeightParams& params) {
    using OperationType = ttnn::operations::aten_conv2d::AtenConv2dPrepareWeightDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(params, OperationType::tensor_args_t{.weight = weight});
}

}  // namespace ttnn::prim
