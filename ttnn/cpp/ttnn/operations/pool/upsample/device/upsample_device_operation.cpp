// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/pool/upsample/device/upsample_device_operation.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/pool/upsample/device/upsample_common.hpp"
#include "ttnn/device_operation.hpp"

#include <cmath>
#include <limits>

namespace ttnn::prim {

static std::array<uint32_t, 4> get_input_shape(const UpsampleParams& args, const Tensor& input) {
    // For bilinear mode, input is haloed - use sliding_window_config for original dimensions
    if (args.mode == "bilinear" && args.sliding_window_config.has_value()) {
        const auto& swc = args.sliding_window_config.value();
        return {swc.batch_size, swc.input_hw.first, swc.input_hw.second, swc.channels};
    }
    const auto& s = input.logical_shape();
    return {s[0], s[1], s[2], s[3]};
}

UpsampleOperation::program_factory_t UpsampleOperation::select_program_factory(
    const operation_attributes_t& args, const Tensor& input) {
    if (args.mode == "bilinear") {
        return UpsampleBilinearProgramFactory{};
    }

    operations::pool::upsample::UpsamplePath path =
        operations::pool::upsample::select_upsample_path(input, args.scale_factor_h, args.scale_factor_w, args.mode);

    if (path == operations::pool::upsample::UpsamplePath::INTEGER_OPTIMIZED) {
        if (input.is_sharded()) {
            return UpsampleMultiCoreShardedProgramFactory{};
        }
        return UpsampleMultiCoreInterleavedProgramFactory{};
    }

    return UpsampleNearestFloatProgramFactory{};
}

// TODO(#45821): with a custom compute_program_hash, every call, with or without
// runtime_shapes, skips the framework's exact canonical-key check, so a 64-bit
// hash collision gives a wrong cache hit instead of a miss. A framework hook
// that keeps the canonical encoding would restore the check.
ttsl::hash::hash_t UpsampleOperation::compute_program_hash(const operation_attributes_t& args, const Tensor& input) {
    // The flag stays out of the full hash. Where it has no effect, the program
    // is the same either way.
    const auto full_hash = [&] {
        auto without_flag = args;
        without_flag.runtime_shapes = false;
        return ttsl::hash::hash_objects_with_default_seed(
            ttsl::hash::type_hash<UpsampleOperation>, without_flag, input);
    };
    if (!upsample_interleaved_is_shape_free(args, input)) {
        return full_hash();
    }
    const auto factory = select_program_factory(args, input);
    if (!std::holds_alternative<UpsampleMultiCoreInterleavedProgramFactory>(factory)) {
        return full_hash();
    }
    // The kernels take the row counts and the output height and width at run
    // time. The row width sets the page sizes, and up to one row per core the
    // core set and the input buffering follow the row count, so those stay in
    // the key. At exactly one row per core the input is single-buffered, hence
    // `>`.
    const auto grid = input.device()->compute_with_storage_grid_size();
    const uint32_t num_rows = input.physical_volume() / input.padded_shape()[-1];
    const uint32_t rows_key = num_rows > grid.x * grid.y ? 0 : num_rows;
    return tt::tt_metal::operation::hash_operation<UpsampleOperation>(
        args,
        factory.index(),
        input.dtype(),
        input.layout(),
        input.memory_config(),
        input.padded_shape().rank(),
        input.padded_shape()[-1],
        input.tensor_spec().tensor_layout().get_alignment(),
        rows_key);
}

void UpsampleOperation::validate_on_program_cache_miss(const operation_attributes_t& args, const Tensor& input) {
    // Basic tensor validation
    TT_FATAL(input.storage_type() == ttnn::StorageType::DEVICE, "Input tensor must be on device");
    TT_FATAL(input.is_allocated(), "Input tensor must have allocated buffer");

    // Scale factor validation
    TT_FATAL(args.scale_factor_h > 0.0f, "scale_factor_h must be positive, got {}", args.scale_factor_h);
    TT_FATAL(args.scale_factor_w > 0.0f, "scale_factor_w must be positive, got {}", args.scale_factor_w);

    // Mode validation
    TT_FATAL(args.mode == "bilinear" || args.mode == "nearest", "mode must be 'nearest' or 'bilinear'");

    // Bilinear-specific requirements
    if (args.mode == "bilinear") {
        TT_FATAL(
            operations::pool::upsample::is_integer_scale(args.scale_factor_h) &&
                operations::pool::upsample::is_integer_scale(args.scale_factor_w),
            "bilinear mode requires integer scale factors, got ({}, {})",
            args.scale_factor_h,
            args.scale_factor_w);
        TT_FATAL(input.dtype() == tt::tt_metal::DataType::BFLOAT16, "Bilinear upsample requires BFLOAT16 input");
        TT_FATAL(input.memory_config().is_sharded(), "Bilinear upsample requires sharded input tensor");
        TT_FATAL(
            input.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
            "Bilinear upsample requires HEIGHT_SHARDED input tensor");
    }

    // TILE layout requirements
    if (input.layout() == tt::tt_metal::Layout::TILE) {
        TT_FATAL(
            input.padded_shape() == input.logical_shape(), "Tiled input must be tile-aligned (no padding difference)");
    }

    // Path validation with detailed error message
    operations::pool::upsample::UpsamplePath path =
        operations::pool::upsample::select_upsample_path(input, args.scale_factor_h, args.scale_factor_w, args.mode);
    TT_FATAL(
        path != operations::pool::upsample::UpsamplePath::UNSUPPORTED,
        "{}",
        operations::pool::upsample::generate_unsupported_config_message(
            input, args.scale_factor_h, args.scale_factor_w, args.mode));
}

UpsampleOperation::spec_return_value_t UpsampleOperation::compute_output_specs(
    const operation_attributes_t& args, const Tensor& input) {
    const auto input_shape = get_input_shape(args, input);

    // Compute output dimensions (floor for PyTorch compatibility).
    // launch() calls this before validate_on_program_cache_miss, so the shape checks must live here.
    const uint32_t out_n = input_shape[0];
    const float out_h_f = std::floor(input_shape[1] * args.scale_factor_h);
    const float out_w_f = std::floor(input_shape[2] * args.scale_factor_w);
    TT_FATAL(
        out_n > 0 && out_h_f >= 1.0f && out_w_f >= 1.0f,
        "upsample: output shape must be non-empty, got N={}, H={}, W={} for input H={}, W={} with scale ({}, {})",
        out_n,
        out_h_f,
        out_w_f,
        input_shape[1],
        input_shape[2],
        args.scale_factor_h,
        args.scale_factor_w);
    constexpr float uint32_limit = static_cast<float>(std::numeric_limits<uint32_t>::max());
    TT_FATAL(
        out_h_f < uint32_limit && out_w_f < uint32_limit,
        "upsample: output H={}, W={} for input H={}, W={} with scale ({}, {}) overflows uint32",
        out_h_f,
        out_w_f,
        input_shape[1],
        input_shape[2],
        args.scale_factor_h,
        args.scale_factor_w);
    const uint32_t out_h = static_cast<uint32_t>(out_h_f);
    const uint32_t out_w = static_cast<uint32_t>(out_w_f);
    const uint32_t out_c = input_shape[3];
    const ttnn::Shape output_shape({out_n, out_h, out_w, out_c});

    constexpr auto output_layout = tt::tt_metal::Layout::ROW_MAJOR;
    const auto output_dtype =
        input.dtype() == tt::tt_metal::DataType::BFLOAT8_B ? tt::tt_metal::DataType::BFLOAT16 : input.dtype();

    auto make_spec = [&](const tt::tt_metal::MemoryConfig& mc) {
        return tt::tt_metal::TensorSpec(
            output_shape, tt::tt_metal::TensorLayout(output_dtype, tt::tt_metal::PageConfig(output_layout), mc));
    };

    const auto& input_mc = input.memory_config();

    // ND sharded → float path (always)
    if (input_mc.is_sharded() && input_mc.created_with_nd_shard_spec()) {
        return make_spec(operations::pool::upsample::compute_nd_output_mem_config(
            input_mc, args.scale_factor_h, args.scale_factor_w));
    }

    // Non-sharded output
    if (!args.output_mem_config.is_sharded()) {
        return make_spec(args.output_mem_config);
    }

    // Sharded output - need input to be sharded too
    TT_FATAL(input_mc.is_sharded(), "Output memory config is sharded but input memory config is not sharded");

    // Determine path and compute output mem config accordingly
    operations::pool::upsample::UpsamplePath path =
        operations::pool::upsample::select_upsample_path(input, args.scale_factor_h, args.scale_factor_w, args.mode);

    if (path == operations::pool::upsample::UpsamplePath::INTEGER_OPTIMIZED) {
        return make_spec(operations::pool::upsample::compute_integer_output_mem_config(
            args.output_mem_config, input, args.mode, args.scale_factor_h, args.scale_factor_w, out_n, out_h, out_w));
    }

    return make_spec(operations::pool::upsample::compute_float_output_mem_config(input_mc, out_n, out_h, out_w));
}

UpsampleOperation::tensor_return_value_t UpsampleOperation::create_output_tensors(
    const operation_attributes_t& args, const Tensor& input) {
    return create_device_tensor(compute_output_specs(args, input), input.device());
}

ttnn::Tensor upsample(
    const ttnn::Tensor& input_tensor,
    const float scale_factor_h,
    const float scale_factor_w,
    const std::string& mode,
    const MemoryConfig& output_mem_config,
    const DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<ttnn::operations::sliding_window::SlidingWindowConfig>& sliding_window_config,
    bool runtime_shapes) {
    return ttnn::device_operation::launch<UpsampleOperation>(
        UpsampleParams{
            .scale_factor_h = scale_factor_h,
            .scale_factor_w = scale_factor_w,
            .mode = mode,
            .output_mem_config = output_mem_config,
            .compute_kernel_config = compute_kernel_config,
            .sliding_window_config = sliding_window_config,
            .runtime_shapes = runtime_shapes},
        input_tensor);
}

}  // namespace ttnn::prim
