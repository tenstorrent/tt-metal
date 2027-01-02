// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <ttnn/operations/pool/rotate/device/rotate_device_operation.hpp>

#include <cmath>
#include <limits>
#include <ttnn/tensor/types.hpp>
#include <ttnn/tensor/tensor_spec.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/tensor_layout_apis_with_custom_alignment.hpp>
#include <ttnn/operations/pool/device/kernels/fixed_point_arithmetic.hpp>

namespace ttnn::operations::rotate {

namespace {

// The kernels compute the source position of each output pixel in Q16.16 (int32_t). It is affine in the output pixel,
// so its extremes are at the image corners.
void validate_fixed_point_range(
    const RotateDeviceOperation::operation_attributes_t& operation_attributes, const ttnn::Shape& input_shape) {
    using fixed_point_arithmetic::FIXED_ONE;

    TT_FATAL(
        std::isfinite(operation_attributes.angle), "Rotation angle must be finite, got {}", operation_attributes.angle);

    const double last_x = static_cast<double>(input_shape[2]) - 1.0;
    const double last_y = static_cast<double>(input_shape[1]) - 1.0;
    double center_x = last_x / 2.0;
    double center_y = last_y / 2.0;
    if (operation_attributes.center.has_value()) {
        center_x = std::get<0>(operation_attributes.center.value()) - 0.5f;
        center_y = std::get<1>(operation_attributes.center.value()) - 0.5f;
    }

    // Truncate as float_to_fixed does, but in double, where no input overflows.
    const float angle_rad = operation_attributes.angle * M_PI / 180.0f;
    const double cos_angle = std::trunc(std::cos(angle_rad) * FIXED_ONE) / FIXED_ONE;
    const double sin_angle = std::trunc(std::sin(angle_rad) * FIXED_ONE) / FIXED_ONE;
    const double center_x_q16 = std::trunc(center_x * FIXED_ONE);
    const double center_y_q16 = std::trunc(center_y * FIXED_ONE);

    // FIXED_HALF is what fixed_to_int_round adds. NaN compares false.
    const auto fits = [](double q16) {
        return std::abs(q16) <= std::numeric_limits<int32_t>::max() - fixed_point_arithmetic::FIXED_HALF;
    };
    // The bilinear reader narrows the rotated offset to int32_t before it adds the center, the nearest one does not.
    const bool narrows_rotated_offset = operation_attributes.interpolation_mode == "bilinear";
    for (const double x : {0.0, last_x}) {
        for (const double y : {0.0, last_y}) {
            const double dx = (x * FIXED_ONE) - center_x_q16;
            const double dy = (y * FIXED_ONE) - center_y_q16;
            const double rotated_dx = (dx * cos_angle) - (dy * sin_angle);
            const double rotated_dy = (dx * sin_angle) + (dy * cos_angle);
            TT_FATAL(
                fits(x * FIXED_ONE) && fits(y * FIXED_ONE) && fits(dx) && fits(dy) && fits(rotated_dx + center_x_q16) &&
                    fits(rotated_dy + center_y_q16) &&
                    (!narrows_rotated_offset || (fits(rotated_dx) && fits(rotated_dy))),
                "Rotating a {}x{} (HxW) input by {} degrees about center ({}, {}) with {} interpolation needs "
                "coordinates or offsets from the center outside (-32767.5, 32767.5), the Q16.16 range of the kernels",
                input_shape[1],
                input_shape[2],
                operation_attributes.angle,
                center_x + 0.5,
                center_y + 0.5,
                operation_attributes.interpolation_mode);
        }
    }
}

}  // namespace

RotateDeviceOperation::program_factory_t RotateDeviceOperation::select_program_factory(
    const operation_attributes_t& operation_attributes, const tensor_args_t& /* tensor_args */) {
    if (operation_attributes.interpolation_mode == "bilinear") {
        return BilinearProgramFactory{};
    }
    return NearestProgramFactory{};
}

void RotateDeviceOperation::validate_inputs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;

    // Tensor rank
    TT_FATAL(
        input.logical_shape().rank() == 4,
        "Input tensor must be 4D (N, H, W, C), got rank {}",
        input.logical_shape().rank());

    // Layout
    TT_FATAL(input.layout() == Layout::ROW_MAJOR, "Input tensor must be in ROW_MAJOR layout");

    // Dtype
    TT_FATAL(
        input.dtype() == DataType::BFLOAT16 || input.dtype() == DataType::FLOAT32,
        "Input tensor dtype must be bfloat16 or float32, got {}",
        input.dtype());

    // On device
    TT_FATAL(input.storage_type() == StorageType::DEVICE, "Input tensor must be on device");

    // Buffer allocated
    TT_FATAL(input.is_allocated(), "Input tensor must be allocated in buffers on device");

    // Expand parameter
    TT_FATAL(
        !operation_attributes.expand,
        "expand=True is not supported. Only same-size rotation (expand=False) is implemented");

    // Interpolation mode validation
    TT_FATAL(
        operation_attributes.interpolation_mode == "nearest" || operation_attributes.interpolation_mode == "bilinear",
        "Only 'nearest' and 'bilinear' interpolation_mode are supported, got '{}'",
        operation_attributes.interpolation_mode);

    validate_fixed_point_range(operation_attributes, input.padded_shape());

    // Memory layout validation - only height sharding is supported
    if (input.is_sharded()) {
        auto mem_layout = input.memory_config().memory_layout();
        TT_FATAL(
            mem_layout == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
            "Only height sharding is supported for rotate operation. Got memory layout {}",
            static_cast<int>(mem_layout));
    }

    // Wide reduction validation for bilinear mode
    if (operation_attributes.interpolation_mode == "bilinear") {
        constexpr uint32_t MAX_TILES_PER_REDUCTION = 8;
        const uint32_t input_channels = input.padded_shape()[-1];
        TT_FATAL(
            input_channels % tt::constants::TILE_WIDTH == 0,
            "Input tensor last dimension must be divisible by TILE_WIDTH ({}), but got {} in padded shape {}",
            tt::constants::TILE_WIDTH,
            input_channels,
            input.padded_shape());
        const uint32_t in_ntiles_c =
            static_cast<uint32_t>(std::ceil(static_cast<float>(input_channels) / tt::constants::TILE_WIDTH));
        TT_FATAL(
            in_ntiles_c <= MAX_TILES_PER_REDUCTION,
            "Wide reduction (in_ntiles_c > MAX_TILES_PER_REDUCTION) is not supported for bilinear rotate. "
            "in_ntiles_c={} exceeds MAX_TILES_PER_REDUCTION={}. Reduce channel count to <= {}.",
            in_ntiles_c,
            MAX_TILES_PER_REDUCTION,
            MAX_TILES_PER_REDUCTION * tt::constants::TILE_WIDTH);
    }
}

void RotateDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    validate_inputs(operation_attributes, tensor_args);
}

RotateDeviceOperation::spec_return_value_t RotateDeviceOperation::compute_output_specs(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;

    ttnn::Shape output_shape = input.logical_shape();
    ttnn::Shape output_padded = input.padded_shape();

    if (operation_attributes.memory_config.is_sharded()) {
        if (operation_attributes.memory_config.shard_spec().has_value()) {
            auto shard_spec = operation_attributes.memory_config.shard_spec().value();
            MemoryConfig mem_config = MemoryConfig(
                operation_attributes.memory_config.memory_layout(),
                operation_attributes.memory_config.buffer_type(),
                shard_spec);
            return tt::tt_metal::TensorSpec(
                output_shape,
                tt::tt_metal::TensorLayout(input.dtype(), tt::tt_metal::PageConfig(Layout::ROW_MAJOR), mem_config));
        }
        if (operation_attributes.memory_config.nd_shard_spec().has_value()) {
            return tt::tt_metal::TensorSpec(
                output_shape,
                tt::tt_metal::TensorLayout(
                    input.dtype(), tt::tt_metal::PageConfig(Layout::ROW_MAJOR), operation_attributes.memory_config));
        }
    }

    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::experimental::tensor_layout_from_padded_shape(
            input.dtype(),
            tt::tt_metal::PageConfig(Layout::ROW_MAJOR),
            operation_attributes.memory_config,
            output_shape,
            output_padded));
}

RotateDeviceOperation::tensor_return_value_t RotateDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

}  // namespace ttnn::operations::rotate

namespace ttnn::prim {

ttnn::Tensor rotate(
    const Tensor& input,
    float angle,
    const std::optional<std::tuple<float, float>>& center,
    float fill,
    bool expand,
    const std::string& interpolation_mode,
    const std::optional<MemoryConfig>& memory_config) {
    using Op = ttnn::operations::rotate::RotateDeviceOperation;
    const Op::operation_attributes_t attributes{
        angle, center, fill, expand, interpolation_mode, memory_config.value_or(input.memory_config())};
    const Op::tensor_args_t tensor_args{input};
    // An empty input rotates to an empty output, and the factories divide by its dims.
    if (input.logical_volume() == 0) {
        Op::validate_on_program_cache_miss(attributes, tensor_args);
        return Op::create_output_tensors(attributes, tensor_args);
    }
    return ttnn::device_operation::launch<Op>(attributes, tensor_args);
}

}  // namespace ttnn::prim
