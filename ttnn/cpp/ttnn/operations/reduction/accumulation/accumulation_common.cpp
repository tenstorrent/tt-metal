// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "accumulation_common.hpp"
#include "ttnn/operations/reduction/reduce_op_validation.hpp"
#include "ttnn/operations/data_movement/clone/clone.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/tensor/layout/tensor_layout.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/tensor/tensor_spec.hpp"

namespace ttnn::operations::reduction::accumulation::common {

Tensor preprocess_input_tensor(
    const Tensor& input_tensor,
    const int32_t& cum_axis,
    permutation_t& permutation,
    int32_t& accumulation_axis,
    std::optional<DataType>& dtype,
    bool reverse_order,
    ttnn::prim::AccumulationOp op) {
    Tensor processed_tensor = input_tensor;
    const auto& input_dtype = input_tensor.dtype();
    // MX (Quasar): the scan kernels accumulate in bfloat16 (tile axes) or in 32-bit Dest (any other axis), and a
    // running total packed to MX would be re-quantized block by block. An MX input is supported through the typecast
    // below, with an explicit bfloat16 / float32 dtype.
    TT_FATAL(
        !tt::tt_metal::is_mx(dtype.value_or(input_dtype)),
        "ttnn accumulation operations (cumprod, cumsum) do not support an MX {} ({}). Pass dtype=ttnn.bfloat16 or "
        "dtype=ttnn.float32 to accumulate an MX input in that format.",
        dtype.has_value() && tt::tt_metal::is_mx(*dtype) ? "output dtype" : "input without an explicit dtype",
        dtype.value_or(input_dtype));
    if (dtype.has_value() && (input_dtype != *dtype)) {
        processed_tensor = ttnn::typecast(input_tensor, input_dtype, *dtype);
    }
    const auto& input_shape = processed_tensor.logical_shape();
    const auto& input_rank = input_shape.rank();
    if (input_rank - cum_axis < FOUR_DIMENSIONS) {
        int32_t final_rank = input_rank;
        int32_t final_cum_axis = cum_axis;
        if (input_rank < FOUR_DIMENSIONS) {
            ttsl::SmallVector<uint32_t> new_dims = {};
            for (int32_t i = input_rank; i < FOUR_DIMENSIONS; ++i) {
                new_dims.push_back(1);
            }
            new_dims.insert(new_dims.end(), input_shape.cbegin(), input_shape.cend());
            ttnn::Shape new_shape(new_dims);

            processed_tensor = ttnn::reshape(processed_tensor, new_shape);

            // Update params
            final_rank = FOUR_DIMENSIONS;
            final_cum_axis += (FOUR_DIMENSIONS - input_rank);
        }

        // A scan the tile-axis kernel supports runs along H or W in place. Moving H or W to dim 0
        // would pad every remaining element out to its own row or tile: 32x the memory, and 1024x
        // for a 1D tensor (#23264).
        if (ttnn::prim::is_tile_axis_accumulation(
                processed_tensor, final_cum_axis, processed_tensor.dtype(), reverse_order, op)) {
            permutation.clear();
            accumulation_axis = final_cum_axis;
            return processed_tensor;
        }

        // Create permutation that just swaps cumulation axis with the first dim
        permutation = std::decay_t<decltype(permutation)>(final_rank);
        std::iota(permutation.begin(), permutation.end(), FIRST_DIMENSION);
        accumulation_axis = FIRST_DIMENSION;
        permutation[accumulation_axis] = final_cum_axis;
        permutation[final_cum_axis] = accumulation_axis;

        return ttnn::permute(processed_tensor, permutation, processed_tensor.memory_config());
    }
    accumulation_axis = cum_axis;

    return processed_tensor;
}

Tensor postprocess_output_tensor(
    const Tensor& output_tensor,
    const int32_t& dim,
    const permutation_t& permutation,
    const ttnn::Shape& original_shape,
    const int32_t& original_rank) {
    Tensor processed_tensor = output_tensor;

    if (original_rank - dim < FOUR_DIMENSIONS) {
        // An empty permutation means the scan ran along a tile axis in place.
        if (!permutation.empty()) {
            processed_tensor = ttnn::permute(processed_tensor, permutation, processed_tensor.memory_config());
        }
        if (original_rank < FOUR_DIMENSIONS) {
            processed_tensor = ttnn::reshape(processed_tensor, original_shape);
        }
    }

    return processed_tensor;
}

void validate_output_tensor(const Tensor& input_tensor, const Tensor& output_tensor) {
    TT_FATAL(is_device_tensor(output_tensor), "Preallocated output tensor must be on device");
    TT_FATAL(
        input_tensor.logical_shape() == output_tensor.logical_shape(),
        "Shape mismatch: input tensor shape {} does not match output tensor shape {}.",
        input_tensor.logical_shape(),
        output_tensor.logical_shape());
}

Tensor accumulation_invoke(
    const Tensor& input_tensor,
    int64_t dim,
    std::optional<ttnn::DataType> dtype,
    std::optional<Tensor> optional_out,
    const bool& reverse_order,
    const std::optional<MemoryConfig>& memory_config,
    ttnn::prim::AccumulationOp op,
    bool disable_compensation) {
    const auto& input_shape = input_tensor.logical_shape();
    const int32_t& input_rank = input_shape.rank();

    // Checked here, before the permute that moves the scan axis to dim 0.
    const std::string_view op_name = op == ttnn::prim::AccumulationOp::CUMPROD ? "ttnn.cumprod" : "ttnn.cumsum";
    ttnn::prim::validate_reduce_op_default_tile(input_tensor, op_name, "the input");
    if (optional_out.has_value()) {
        validate_output_tensor(input_tensor, *optional_out);
        ttnn::prim::validate_reduce_op_default_tile(*optional_out, op_name, "the output");
    }

    if (input_tensor.logical_volume() == 0) {
        if (optional_out.has_value()) {
            return optional_out.value();
        }
        // Nothing to copy, and a clone that changes dtype would build a program with no work.
        return create_device_tensor(
            tt::tt_metal::TensorSpec(
                input_shape,
                tt::tt_metal::TensorLayout(
                    dtype.value_or(input_tensor.dtype()),
                    input_tensor.tensor_spec().page_config(),
                    memory_config.value_or(input_tensor.memory_config()))),
            input_tensor.device(),
            input_tensor.tensor_topology());
    }

    if (input_rank == 0) {
        if (!optional_out.has_value()) {
            // clone rejects an integer -> float conversion; typecast covers every dtype change.
            if (dtype.has_value() && *dtype != input_tensor.dtype()) {
                return ttnn::typecast(input_tensor, *dtype, memory_config);
            }
            return ttnn::clone(input_tensor, std::nullopt, memory_config, /*compute_kernel_config=*/std::nullopt);
        }
        ttnn::copy(input_tensor, optional_out.value());
        return optional_out.value();
    }

    TT_FATAL(
        ((dim >= -static_cast<decltype(dim)>(input_shape.rank())) &&
         (dim < static_cast<decltype(dim)>(input_shape.rank()))),
        "The requested accumulation axis is {}, while the input tensor has rank {}.",
        dim,
        input_tensor.padded_shape().rank());

    // Normalize negative dim
    const int32_t cum_axis = (dim < 0) ? (dim + input_rank) : dim;

    Tensor wip_tensor = input_tensor;
    ttsl::SmallVector<int64_t> permutation;
    int32_t accumulation_axis;
    wip_tensor =
        common::preprocess_input_tensor(wip_tensor, cum_axis, permutation, accumulation_axis, dtype, reverse_order, op);
    wip_tensor = ttnn::prim::accumulation(
        wip_tensor,
        accumulation_axis,
        dtype,
        reverse_order,
        std::nullopt,
        memory_config.has_value() ? memory_config.value() : wip_tensor.memory_config(),
        op,
        disable_compensation);
    wip_tensor = common::postprocess_output_tensor(wip_tensor, cum_axis, permutation, input_shape, input_rank);
    if (optional_out.has_value()) {
        // TODO(#37807):
        // This is a temporary fix, the op needs to be refactored to apply the output directly to optional_out,
        // or pass in optional_out as a reference.
        optional_out->tensor_attributes->get_storage() = wip_tensor.tensor_attributes->get_storage();
    }
    return wip_tensor;
}

}  // namespace ttnn::operations::reduction::accumulation::common
