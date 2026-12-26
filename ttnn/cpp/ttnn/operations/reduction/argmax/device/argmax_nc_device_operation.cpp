// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "argmax_nc_device_operation.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"
#include "argmax_utils.hpp"

#include "ttnn/device_operation.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

bool is_page_compatible_row_major_output(const Tensor& input, int32_t dim, bool keepdim, const Tensor& output) {
    const auto expected_shape = ttnn::Shape(get_output_shape(input, dim, keepdim));
    const auto& actual_shape = output.logical_shape();
    // The writer fills the output's pages in order, one per result row, so the output may not carry padding:
    // padded rows between the logical ones would shift every row after them.
    return output.padded_shape() == actual_shape && actual_shape.rank() > 0 &&
           actual_shape.volume() == expected_shape.volume() && actual_shape[-1] == expected_shape[-1];
}

void ArgMaxNCDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    ttnn::prim::validate_reduce_op_default_tile(tensor_args.input, "ArgMax", "the input");
    if (tensor_args.preallocated_output.has_value()) {
        ttnn::prim::validate_reduce_op_default_tile(*tensor_args.preallocated_output, "ArgMax", "the output");
    }
    const auto& input = tensor_args.input;

    TT_FATAL(
        input.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
        "argmax_nc: only INTERLEAVED input memory layout is supported, got {}",
        input.memory_config().memory_layout());

    TT_FATAL(
        args.output_mem_config.memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
        "argmax_nc: only INTERLEAVED output memory layout is supported, got {}",
        args.output_mem_config.memory_layout());

    const bool row_major = input.layout() == tt::tt_metal::Layout::ROW_MAJOR;
    TT_FATAL(
        row_major || input.layout() == tt::tt_metal::Layout::TILE,
        "argmax_nc: input must be in TILE or ROW_MAJOR layout, got {}",
        input.layout());

    TT_FATAL(
        input.dtype() == tt::tt_metal::DataType::BFLOAT16 || input.dtype() == tt::tt_metal::DataType::FLOAT32,
        "argmax_nc: only BFLOAT16 or FLOAT32 inputs are supported, got {}",
        input.dtype());

    const auto& input_shape = input.padded_shape();
    const int32_t rank = static_cast<int32_t>(input_shape.rank());
    TT_FATAL(rank >= 2, "argmax_nc: input rank must be >= 2, got {}", rank);
    // A ROW_MAJOR input is reduced row against row as it is stored, and the result is written with the logical
    // extents, so padding (ttnn.untilize can keep a tile's) would be reduced as data. ttnn.argmax tilizes such an
    // input first.
    TT_FATAL(
        !row_major || input_shape == input.logical_shape(),
        "argmax_nc: a ROW_MAJOR input must not be padded (logical shape {}, padded shape {})",
        input.logical_shape(),
        input_shape);

    const int32_t normalized_dim = normalize_dim(args.dim, rank);
    // A TILE input is reduced tile against tile, so the dim must lie outside the tile (non-HW). A
    // ROW_MAJOR input is reduced row against row, so only the dim along the row is excluded.
    const int32_t dim_end = row_major ? rank - 1 : rank - 2;
    TT_FATAL(
        normalized_dim >= 0 && normalized_dim < dim_end,
        "argmax_nc: reduction dim (normalized={}) must be in [0, {}) for a {} input.",
        normalized_dim,
        dim_end,
        input.layout());

    if (tensor_args.preallocated_output.has_value()) {
        const auto& out = tensor_args.preallocated_output.value();
        TT_FATAL(
            out.dtype() == tt::tt_metal::DataType::UINT32,
            "argmax_nc: preallocated output must be UINT32, got {}",
            out.dtype());
        TT_FATAL(
            out.layout() == input.layout(),
            "argmax_nc: preallocated output must have the input's layout {}, got {}",
            input.layout(),
            out.layout());
        if (row_major) {
            TT_FATAL(
                out.memory_config().memory_layout() == tt::tt_metal::TensorMemoryLayout::INTERLEAVED,
                "argmax_nc: preallocated output must be INTERLEAVED, got {}",
                out.memory_config().memory_layout());
            // The writer fills the output page by page, so the pages must match; the rank need not.
            TT_FATAL(
                is_page_compatible_row_major_output(input, args.dim, args.keepdim, out),
                "argmax_nc: preallocated output is not page-compatible with the reduction result! Got : {}, "
                "expected: {} (or any shape with the same volume and last dimension)",
                out.logical_shape(),
                ttnn::Shape(get_output_shape(input, args.dim, args.keepdim)));
        }
    }
}

tt::tt_metal::TensorSpec ArgMaxNCDeviceOperation::compute_output_specs(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output->tensor_spec();
    }

    const auto& input = tensor_args.input;

    // ROW_MAJOR input: the writer fills the rows of the final result, so this is the user-visible shape.
    if (input.layout() == tt::tt_metal::Layout::ROW_MAJOR) {
        return tt::tt_metal::TensorSpec(
            ttnn::Shape(get_output_shape(input, args.dim, args.keepdim)),
            tt::tt_metal::TensorLayout(
                tt::tt_metal::DataType::UINT32,
                tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR),
                args.output_mem_config));
    }

    const auto& input_shape = input.logical_shape();
    const int32_t rank = static_cast<int32_t>(input_shape.rank());
    const int32_t normalized_dim = normalize_dim(args.dim, rank);

    // Output logical shape: same as input logical shape but with the reduced
    // dim set to 1 (keepdim semantics). TensorLayout(TILE) will pad the
    // inner-2 dims to tile dims internally. The host-facing `argmax` wrapper
    // is responsible for untilizing / squeezing / slicing to match the
    // user-visible contract.
    auto output_shape = input_shape;
    output_shape[normalized_dim] = 1;

    return tt::tt_metal::TensorSpec(
        output_shape,
        tt::tt_metal::TensorLayout(
            tt::tt_metal::DataType::UINT32,
            tt::tt_metal::PageConfig(tt::tt_metal::Layout::TILE),
            args.output_mem_config));
}

Tensor ArgMaxNCDeviceOperation::create_output_tensors(
    const operation_attributes_t& operation_attributes, const tensor_args_t& tensor_args) {
    if (tensor_args.preallocated_output.has_value()) {
        return tensor_args.preallocated_output.value();
    }
    return create_device_tensor(compute_output_specs(operation_attributes, tensor_args), tensor_args.input.device());
}

Tensor argmax_nc(
    const Tensor& input,
    int32_t dim,
    bool keepdim,
    const std::optional<Tensor>& preallocated_output,
    const tt::tt_metal::MemoryConfig& output_mem_config,
    const ttnn::DeviceComputeKernelConfig& compute_kernel_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using OperationType = ArgMaxNCDeviceOperation;

    auto operation_attributes = OperationType::operation_attributes_t{
        .dim = dim,
        // Not read for a TILE input; pinned so it cannot split the program cache there.
        .keepdim = input.layout() == tt::tt_metal::Layout::ROW_MAJOR ? keepdim : true,
        .output_mem_config = output_mem_config,
        .compute_kernel_config = compute_kernel_config,
        .sub_core_grids = sub_core_grids,
    };
    auto tensor_args = OperationType::tensor_args_t{
        .input = input,
        .preallocated_output = preallocated_output,
    };

    return ttnn::device_operation::launch<OperationType>(operation_attributes, tensor_args);
}

}  // namespace ttnn::prim
