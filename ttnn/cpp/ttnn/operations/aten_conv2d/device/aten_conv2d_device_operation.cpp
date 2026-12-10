// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_conv2d_device_operation.hpp"

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/tensor/tensor_types.hpp>

#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::aten_conv2d {

using namespace tt::tt_metal;

namespace {

// The op's own matmul fidelity where the call gives none (aten_conv2d's math_fidelity): HiFi2 bfloat16 (the Python's
// aten_conv2d_device.BF16_MATH_FIDELITY), the core's HiFi4 float32.
constexpr MathFidelity kBf16MathFidelity = MathFidelity::HiFi2;
constexpr MathFidelity kDefaultMathFidelity = MathFidelity::HiFi4;

// torch's output extent of one spatial dim (Python floor division; the entry has checked it is >= 1).
uint32_t conv_extent(uint32_t size, uint32_t k, uint32_t s, uint32_t p, uint32_t d) {
    const int64_t num = static_cast<int64_t>(size) + (2 * static_cast<int64_t>(p)) -
                        (static_cast<int64_t>(d) * (static_cast<int64_t>(k) - 1)) - 1;
    return static_cast<uint32_t>((num / static_cast<int64_t>(s)) + 1);
}

MemoryConfig dram_interleaved() { return MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}; }

// Two tensors share memory when they sit in one buffer type and their per-bank address ranges intersect (a view
// wraps the same address in a Buffer of its own, so pointers are not compared).
bool shares_memory(const Tensor& a, const Tensor& b) {
    const Buffer* ba = a.buffer();
    const Buffer* bb = b.buffer();
    if (ba->buffer_type() != bb->buffer_type()) {
        return false;
    }
    const uint64_t a_lo = ba->address();  // smuggled-rta-ok: overlap check in validation, never a runtime arg
    const uint64_t b_lo = bb->address();  // smuggled-rta-ok: overlap check in validation, never a runtime arg
    return a_lo < b_lo + bb->aligned_size_per_bank() && b_lo < a_lo + ba->aligned_size_per_bank();
}

void check_memory_sharing(const AtenConv2dInputs& t) {
    if (t.output.has_value()) {
        // The output is written in phase C; refuse any sharing instead of proving the read order per input.
        TT_FATAL(!shares_memory(*t.output, t.x), "aten_conv2d: output_tensor shares memory with x (in place refused)");
        TT_FATAL(!shares_memory(*t.output, t.weight), "aten_conv2d: output_tensor shares memory with the weight");
        TT_FATAL(
            !t.bias.has_value() || !shares_memory(*t.output, *t.bias),
            "aten_conv2d: output_tensor shares memory with the bias");
        TT_FATAL(
            !t.scratch.has_value() || !shares_memory(*t.output, *t.scratch),
            "aten_conv2d: scratch_tensor shares memory with output_tensor");
    }
    if (t.scratch.has_value()) {
        TT_FATAL(t.scratch->device() == t.x.device(), "aten_conv2d: scratch_tensor must be on x's mesh device");
        TT_FATAL(!shares_memory(*t.scratch, t.x), "aten_conv2d: scratch_tensor shares memory with x");
        TT_FATAL(!shares_memory(*t.scratch, t.weight), "aten_conv2d: scratch_tensor shares memory with the weight");
        TT_FATAL(
            !t.bias.has_value() || !shares_memory(*t.scratch, *t.bias),
            "aten_conv2d: scratch_tensor shares memory with the bias");
    }
}

}  // namespace

planner::ConvPlanInputs conv_plan_inputs(const AtenConv2dParams& attrs, const Tensor& x, bool has_bias) {
    auto* device = x.device();
    const auto& shape = x.logical_shape();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const CoreCoord dram = device->dram_grid_size();
    const DataType dtype = x.dtype();
    const uint32_t tile = tt::tt_metal::tile_size(dtype);
    const bool fp32_dest = true;  // default_compute_kernel_config
    return planner::ConvPlanInputs{
        .x_shape = {shape[0], shape[1], shape[2], shape[3]},
        .nchw = true,
        .out_channels = attrs.out_channels,
        .kernel_size = attrs.kernel_size,
        .stride = attrs.stride,
        .padding = {attrs.padding[0], attrs.padding[0], attrs.padding[1], attrs.padding[1]},
        .dilation = attrs.dilation,
        .groups = attrs.groups,
        .dtype = dtype,
        .has_bias = has_bias,
        .fp32_sfpu = attrs.fp32_sfpu,
        .win_fallback = attrs.win_fallback,
        .win_fallback_chunk = attrs.win_fallback_chunk,
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .num_banks = static_cast<uint32_t>(dram.x * dram.y),
        .budget_bytes = static_cast<uint32_t>(
            static_cast<double>(tt::tt_metal::hal::get_max_worker_l1_unreserved_size()) *
            planner::L1_BUDGET_FRACTION),
        .l1_alignment = static_cast<uint32_t>(tt::tt_metal::hal::get_l1_alignment()),
        .t_act = tile,
        .t_w = tile,
        // partials: float32 under fp32 DEST (_partials_dtype)
        .t_p = fp32_dest ? tt::tt_metal::tile_size(DataType::FLOAT32) : tt::tt_metal::tile_size(DataType::BFLOAT16),
        .t_out = tile,
        .t_in = tile,
        .math_fidelity = attrs.math_fidelity.value_or(
            dtype == DataType::BFLOAT16 ? kBf16MathFidelity : kDefaultMathFidelity),
        .fp32_dest_acc_en = fp32_dest,
    };
}

planner::ConvPlanInputs conv_nhwc_plan_inputs(const AtenConv2dNhwcParams& attrs, const Tensor& input, bool has_bias) {
    auto* device = input.device();
    const auto& shape = input.logical_shape();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const CoreCoord dram = device->dram_grid_size();
    const DataType dtype = input.dtype();
    const uint32_t tile = tt::tt_metal::tile_size(dtype);
    const bool fp32_dest = true;  // default_compute_kernel_config (16-bit DEST: the Python op's)
    return planner::ConvPlanInputs{
        .x_shape = {shape[0], shape[1], shape[2], shape[3]},
        .nchw = false,
        .out_channels = attrs.out_channels,
        .kernel_size = attrs.kernel_size,
        .stride = attrs.stride,
        .padding = attrs.padding,
        .dilation = attrs.dilation,
        .groups = attrs.groups,
        .dtype = dtype,
        .has_bias = has_bias,
        .fp32_sfpu = false,  // the SFPU matmul is the NCHW entry's mode only (_sfpu_applies)
        .win_fallback = WinFallback::NONE,
        .win_fallback_chunk = 0,
        .grid_x = static_cast<uint32_t>(grid.x),
        .grid_y = static_cast<uint32_t>(grid.y),
        .num_banks = static_cast<uint32_t>(dram.x * dram.y),
        .budget_bytes = static_cast<uint32_t>(
            static_cast<double>(tt::tt_metal::hal::get_max_worker_l1_unreserved_size()) *
            planner::L1_BUDGET_FRACTION),
        .l1_alignment = static_cast<uint32_t>(tt::tt_metal::hal::get_l1_alignment()),
        .t_act = tile,
        .t_w = tile,
        .t_p = fp32_dest ? tt::tt_metal::tile_size(DataType::FLOAT32) : tt::tt_metal::tile_size(DataType::BFLOAT16),
        .t_out = tile,
        .t_in = tile,
        .math_fidelity = attrs.math_fidelity.value_or(
            dtype == DataType::BFLOAT16 ? kBf16MathFidelity : kDefaultMathFidelity),
        .fp32_dest_acc_en = fp32_dest,
    };
}

planner::ConvGeometry conv_nhwc_geometry(const AtenConv2dNhwcParams& attrs, const Tensor& input) {
    const auto& shape = input.logical_shape();
    return planner::conv_geometry(
        {shape[0], shape[1], shape[2], shape[3]},
        attrs.out_channels,
        attrs.kernel_size,
        attrs.stride,
        attrs.padding,
        attrs.dilation,
        attrs.groups,
        input.dtype(),
        static_cast<uint32_t>(tt::tt_metal::hal::get_l1_alignment()),
        /*nchw=*/false);
}

TensorSpec conv_scratch_spec(const planner::ConvPlan& plan, DataType dtype) {
    return TensorSpec(
        ttnn::Shape({1, 1, plan.scratch_tiles * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}),
        TensorLayout(dtype, PageConfig(Layout::TILE), dram_interleaved()));
}

// ---------------------------------------------------------------------------------------------------
// Convolution
// ---------------------------------------------------------------------------------------------------

AtenConv2dDeviceOperation::program_factory_t AtenConv2dDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenConv2dProgramFactory{};
}

void AtenConv2dDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    if (t.output.has_value()) {
        const TensorSpec expected = compute_output_specs(attrs, t);
        const Tensor& out = *t.output;
        TT_FATAL(
            out.logical_shape() == expected.logical_shape(),
            "aten_conv2d: output_tensor shape {} does not match {}",
            out.logical_shape(),
            expected.logical_shape());
        TT_FATAL(
            out.dtype() == expected.data_type(),
            "aten_conv2d: output_tensor dtype {} does not match {}",
            out.dtype(),
            expected.data_type());
        TT_FATAL(
            out.layout() == expected.layout(),
            "aten_conv2d: output_tensor layout {} does not match {}",
            out.layout(),
            expected.layout());
        TT_FATAL(
            out.memory_config() == expected.memory_config(),
            "aten_conv2d: output_tensor memory_config {} does not match {}",
            out.memory_config(),
            expected.memory_config());
        TT_FATAL(
            out.tensor_spec() == expected,
            "aten_conv2d: output_tensor spec {} does not match {}",
            out.tensor_spec(),
            expected);
    }
    TT_FATAL(t.scratch.has_value(), "aten_conv2d: scratch_tensor is required by the program");
    const Tensor& scratch = *t.scratch;
    const planner::ConvPlan& plan = planner::solve_conv_plan(conv_plan_inputs(attrs, t.x, t.bias.has_value()));
    const TensorSpec expected = conv_scratch_spec(plan, t.x.dtype());
    TT_FATAL(scratch.device() == t.x.device(), "aten_conv2d: scratch_tensor must be on x's mesh device");
    TT_FATAL(
        scratch.dtype() == expected.data_type(),
        "aten_conv2d: scratch_tensor dtype {} is not {}",
        scratch.dtype(),
        expected.data_type());
    TT_FATAL(scratch.layout() == Layout::TILE, "aten_conv2d: scratch_tensor layout {} is not TILE", scratch.layout());
    TT_FATAL(
        scratch.memory_config() == expected.memory_config(),
        "aten_conv2d: scratch_tensor memory config {} is not DRAM interleaved",
        scratch.memory_config());
    TT_FATAL(
        scratch.tensor_spec() == expected,
        "aten_conv2d: scratch_tensor spec {} is not the plan's {} (use aten_conv2d_scratch_tensor)",
        scratch.tensor_spec(),
        expected);
    check_memory_sharing(t);
}

void AtenConv2dDeviceOperation::validate_on_program_cache_hit(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& t) {
    check_memory_sharing(t);
}

AtenConv2dDeviceOperation::spec_return_value_t AtenConv2dDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& shape = t.x.logical_shape();
    const uint32_t h_out =
        conv_extent(shape[2], attrs.kernel_size[0], attrs.stride[0], attrs.padding[0], attrs.dilation[0]);
    const uint32_t w_out =
        conv_extent(shape[3], attrs.kernel_size[1], attrs.stride[1], attrs.padding[1], attrs.dilation[1]);
    return TensorSpec(
        ttnn::Shape({shape[0], attrs.out_channels, h_out, w_out}),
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
// The NHWC core (aten_conv2d_nhwc)
// ---------------------------------------------------------------------------------------------------

AtenConv2dNhwcDeviceOperation::program_factory_t AtenConv2dNhwcDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenConv2dNhwcProgramFactory{};
}

void AtenConv2dNhwcDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const Tensor& input = t.input;
    TT_FATAL(input.logical_shape().rank() == 4, "aten_conv2d_nhwc: the input must be 4-D (N, H, W, C)");
    TT_FATAL(input.layout() == Layout::TILE, "aten_conv2d_nhwc: the input must be TILE");
    TT_FATAL(input.memory_config() == dram_interleaved(), "aten_conv2d_nhwc: the input must be DRAM interleaved");
    TT_FATAL(
        input.dtype() == DataType::BFLOAT16 || input.dtype() == DataType::FLOAT32,
        "aten_conv2d_nhwc: input dtype {} (bfloat16 and float32 only)",
        input.dtype());
    const planner::ConvGeometry g = conv_nhwc_geometry(attrs, input);
    const auto ws = planner::prepared_weight_shape(g);
    const auto& wp = t.weight.padded_shape();
    TT_FATAL(
        wp.rank() == 4 && wp[0] == ws[0] && wp[1] == ws[1] && wp[2] == ws[2] && wp[3] == ws[3],
        "aten_conv2d_nhwc: prepared weight shape {} does not match the call's layout",
        wp);
    TT_FATAL(t.weight.dtype() == input.dtype(), "aten_conv2d_nhwc: the weight dtype must be the input's");
    TT_FATAL(t.weight.layout() == Layout::TILE, "aten_conv2d_nhwc: the weight must be TILE");
    if (t.bias.has_value()) {
        const auto& bp = t.bias->padded_shape();
        TT_FATAL(
            bp.rank() == 4 && bp[0] == 1 && bp[1] == 1 && bp[2] == tt::constants::TILE_HEIGHT &&
                bp[3] == g.num_bands * g.N_band_tiles * tt::constants::TILE_WIDTH,
            "aten_conv2d_nhwc: prepared bias shape {} does not match the call's layout",
            bp);
        TT_FATAL(t.bias->dtype() == t.weight.dtype(), "aten_conv2d_nhwc: the bias dtype must be the weight's");
        TT_FATAL(t.bias->layout() == Layout::TILE, "aten_conv2d_nhwc: the bias must be TILE");
    }
}

AtenConv2dNhwcDeviceOperation::spec_return_value_t AtenConv2dNhwcDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const auto& shape = t.input.logical_shape();
    const uint32_t h_out = static_cast<uint32_t>(
        ((static_cast<int64_t>(shape[1]) + attrs.padding[0] + attrs.padding[1] -
          (static_cast<int64_t>(attrs.dilation[0]) * (static_cast<int64_t>(attrs.kernel_size[0]) - 1)) - 1) /
         static_cast<int64_t>(attrs.stride[0])) +
        1);
    const uint32_t w_out = static_cast<uint32_t>(
        ((static_cast<int64_t>(shape[2]) + attrs.padding[2] + attrs.padding[3] -
          (static_cast<int64_t>(attrs.dilation[1]) * (static_cast<int64_t>(attrs.kernel_size[1]) - 1)) - 1) /
         static_cast<int64_t>(attrs.stride[1])) +
        1);
    return TensorSpec(
        ttnn::Shape({shape[0], h_out, w_out, attrs.out_channels}),
        TensorLayout(t.input.dtype(), PageConfig(Layout::TILE), attrs.output_memory_config));
}

AtenConv2dNhwcDeviceOperation::tensor_return_value_t AtenConv2dNhwcDeviceOperation::create_output_tensors(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    return create_device_tensor(compute_output_specs(attrs, t), t.input.device());
}

// ---------------------------------------------------------------------------------------------------
// Weight preparation
// ---------------------------------------------------------------------------------------------------

AtenConv2dPrepareWeightDeviceOperation::program_factory_t
AtenConv2dPrepareWeightDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& /*tensor_args*/) {
    return AtenConv2dPrepareWeightProgramFactory{};
}

void AtenConv2dPrepareWeightDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    // The public entry checked the call (aten_conv2d_prepare_weight); a direct prim caller gets the same shape check.
    const uint32_t rank = t.weight.logical_shape().rank();
    TT_FATAL(rank == 2 || rank == 4, "aten_conv2d_prepare_weight: the weight must be 2-D or 4-D, got rank {}", rank);
    TT_FATAL(
        attrs.groups >= 1 && attrs.out_channels % attrs.groups == 0,
        "aten_conv2d_prepare_weight: out_channels {} not divisible by groups {}",
        attrs.out_channels,
        attrs.groups);
}

AtenConv2dPrepareWeightDeviceOperation::spec_return_value_t
AtenConv2dPrepareWeightDeviceOperation::compute_output_specs(
    const operation_attributes_t& attrs, const tensor_args_t& t) {
    const planner::ConvGeometry g = planner::weight_geometry(
        attrs.out_channels,
        attrs.in_channels_per_group,
        attrs.kernel_size,
        attrs.groups,
        t.weight.dtype(),
        static_cast<uint32_t>(tt::tt_metal::hal::get_l1_alignment()));
    const auto s = planner::prepared_weight_shape(g);
    return TensorSpec(
        ttnn::Shape({s[0], s[1], s[2], s[3]}),
        TensorLayout(t.weight.dtype(), PageConfig(Layout::TILE), dram_interleaved()));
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
    const std::optional<Tensor>& output,
    const std::optional<Tensor>& scratch,
    const ttnn::operations::aten_conv2d::AtenConv2dParams& params) {
    using OperationType = ttnn::operations::aten_conv2d::AtenConv2dDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params,
        OperationType::tensor_args_t{.x = x, .weight = weight, .bias = bias, .output = output, .scratch = scratch});
}

Tensor aten_conv2d_prepare_weight(
    const Tensor& weight, const ttnn::operations::aten_conv2d::AtenConv2dPrepareWeightParams& params) {
    using OperationType = ttnn::operations::aten_conv2d::AtenConv2dPrepareWeightDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(params, OperationType::tensor_args_t{.weight = weight});
}

Tensor aten_conv2d_nhwc(
    const Tensor& input,
    const Tensor& weight,
    const std::optional<Tensor>& bias,
    const ttnn::operations::aten_conv2d::AtenConv2dNhwcParams& params) {
    using OperationType = ttnn::operations::aten_conv2d::AtenConv2dNhwcDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        params, OperationType::tensor_args_t{.input = input, .weight = weight, .bias = bias});
}

}  // namespace ttnn::prim
