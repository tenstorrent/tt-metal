// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "grouped_dynamic_conv_device_operation.hpp"

#include <tt-metalium/data_formats/tile.hpp>

#include "grouped_dynamic_conv_layout.hpp"
#include "metal/common/program_utils.hpp"
#include "metal/common/tensor_validation.hpp"
#include "ttnn/device_operation.hpp"

namespace ttml::metal::ops::grouped_dynamic_conv::device {

namespace {

constexpr uint32_t kTile = tt::constants::TILE_HEIGHT;

void check(const ttnn::Tensor& t, const char* name) {
    check_device_tensor(
        t,
        "GroupedDynamicConv",
        name,
        {.dtypes = {tt::tt_metal::DataType::BFLOAT16},
         .layout = tt::tt_metal::Layout::TILE,
         .buffer_type = tt::tt_metal::BufferType::DRAM});
    TT_FATAL(
        t.logical_shape().rank() == 4U, "GroupedDynamicConv: {} must have rank 4, got {}", name, t.logical_shape());
    check_tile_padding(t, "GroupedDynamicConv", name);
    TT_FATAL(
        t.tensor_spec().tile() == tt::tt_metal::Tile(), "GroupedDynamicConv: {} must use standard 32x32 tiles", name);
}

}  // namespace

void GroupedDynamicConvDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& t) {
    check(t.input, "input");
    check(t.dynamic_kernel, "dynamic_kernel");
    check(t.base_kernel, "base_kernel");
    check_same_device(t.dynamic_kernel, t.input, "GroupedDynamicConv", "dynamic_kernel", "input");
    check_same_device(t.base_kernel, t.input, "GroupedDynamicConv", "base_kernel", "input");
    const auto x = t.input.logical_shape();
    const auto d = t.dynamic_kernel.logical_shape();
    const auto b = t.base_kernel.logical_shape();
    const uint32_t channels = x[3], kernel_size = b[2];
    TT_FATAL(
        x.rank() == 4U && x[1] == 1U && x[2] % kTile == 0U, "input must be [B, 1, S, C] with S % 32 == 0, got {}", x);
    TT_FATAL(channels % kTile == 0U, "channels {} must be a multiple of 32", channels);
    TT_FATAL(
        args.block_size > 0U && kTile % args.block_size == 0U,
        "block_size {} must divide 32 (blocks lie inside one tile)",
        args.block_size);
    TT_FATAL(
        args.group_size > 0U && kTile % args.group_size == 0U && channels % args.group_size == 0U,
        "group_size {} must divide 32 and the {} channels",
        args.group_size,
        channels);
    TT_FATAL(
        b[0] == 1U && b[1] == 1U && b[3] == channels && kernel_size > 0U && kernel_size <= args.block_size,
        "base_kernel must be [1, 1, K, {}] with 0 < K <= block_size {}, got {}",
        channels,
        args.block_size,
        b);
    const uint32_t groups = channels / args.group_size;
    const uint32_t padded_groups = (groups + kTile - 1U) / kTile * kTile;
    TT_FATAL(
        d[0] == x[0] && d[1] == 1U && d[2] == x[2] && d[3] == kernel_size * padded_groups,
        "dynamic_kernel must be [{}, 1, {}, {}], got {}",
        x[0],
        x[2],
        kernel_size * padded_groups,
        d);
    const uint32_t row_tiles = x[0] * x[2] / kTile;
    TT_FATAL(
        args.row_splits > 0U && (args.mode == GroupedDynamicConvMode::GradBase || args.row_splits == 1U) &&
            (args.row_splits - 1U) * rows_per_split(row_tiles, args.row_splits) < row_tiles,
        "row_splits {} must be 1 outside GradBase and leave every split rows of the {} row tiles",
        args.row_splits,
        row_tiles);
    const bool gradient = args.mode != GroupedDynamicConvMode::Forward;
    TT_FATAL(gradient == t.grad_output.has_value(), "grad_output is given exactly for the gradient modes");
    if (gradient) {
        check(t.grad_output.value(), "grad_output");
        check_same_device(t.grad_output.value(), t.input, "GroupedDynamicConv", "grad_output", "input");
        TT_FATAL(t.grad_output->logical_shape() == x, "grad_output must match input's shape {}", x);
    }
    const uint64_t needed = cb_bytes(args.mode, kernel_size, args.group_size);
    const uint64_t available = available_l1_bytes(*t.input.device());
    TT_FATAL(
        needed <= available,
        "GroupedDynamicConv: circular buffers ({} bytes) exceed available worker L1 ({} bytes) for K={}, group_size={}",
        needed,
        available,
        kernel_size,
        args.group_size);
}

spec_return_value_t GroupedDynamicConvDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& t) {
    if (args.mode == GroupedDynamicConvMode::GradBase) {
        const auto& b = t.base_kernel.logical_shape();
        return tt::tt_metal::TensorSpec(
            ttnn::Shape({args.row_splits, 1U, b[2], b[3]}),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::FLOAT32, tt::tt_metal::Layout::TILE, t.input.memory_config()));
    }
    const ttnn::Shape shape =
        args.mode == GroupedDynamicConvMode::GradDynamic ? t.dynamic_kernel.logical_shape() : t.input.logical_shape();
    return tt::tt_metal::TensorSpec(
        shape,
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::BFLOAT16, tt::tt_metal::Layout::TILE, t.input.memory_config()));
}

tensor_return_value_t GroupedDynamicConvDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& t) {
    return ttnn::create_device_tensor(compute_output_specs(args, t), t.input.device());
}

ttsl::hash::hash_t GroupedDynamicConvDeviceOperation::compute_program_hash(
    const operation_attributes_t& args, const tensor_args_t& t) {
    return tt::tt_metal::operation::hash_operation<GroupedDynamicConvDeviceOperation>(args, t);
}

}  // namespace ttml::metal::ops::grouped_dynamic_conv::device

namespace ttnn::prim {

ttnn::Tensor ttml_grouped_dynamic_conv(
    const ttnn::Tensor& input,
    const ttnn::Tensor& dynamic_kernel,
    const ttnn::Tensor& base_kernel,
    ttml::metal::ops::grouped_dynamic_conv::device::GroupedDynamicConvMode mode,
    uint32_t block_size,
    uint32_t group_size,
    const std::optional<ttnn::Tensor>& grad_output,
    uint32_t row_splits) {
    using Op = ttml::metal::ops::grouped_dynamic_conv::device::GroupedDynamicConvDeviceOperation;
    return ttnn::device_operation::launch<Op>(
        Op::operation_attributes_t{
            .mode = mode, .block_size = block_size, .group_size = group_size, .row_splits = row_splits},
        Op::tensor_args_t{
            .input = input, .dynamic_kernel = dynamic_kernel, .base_kernel = base_kernel, .grad_output = grad_output});
}

}  // namespace ttnn::prim
