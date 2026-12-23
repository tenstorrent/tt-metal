// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "softmax_backward.hpp"

#include <enchantum/enchantum.hpp>
#include <tt_stl/assert.hpp>

#include "device/softmax_backward_device_operation.hpp"
#include "ttnn/operations/copy/typecast/typecast.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"
#include "ttnn/operations/data_movement/transpose/transpose.hpp"
#include "ttnn/types.hpp"

namespace ttml::metal {

namespace {

bool kernel_supports(ttnn::DataType dtype) {
    return dtype == ttnn::DataType::BFLOAT16 || dtype == ttnn::DataType::FLOAT32;
}

}  // namespace

ttnn::Tensor softmax_backward(
    const ttnn::Tensor& softmax_output,
    const ttnn::Tensor& grad,
    int32_t dim,
    const std::optional<tt::tt_metal::CoreRangeSet>& sub_core_grids,
    const std::optional<ttnn::Tensor>& preallocated_output) {
    const auto rank = static_cast<int32_t>(softmax_output.logical_shape().rank());
    const int32_t normalized_dim = dim >= 0 ? dim : rank + dim;
    TT_FATAL(
        normalized_dim >= 0 && normalized_dim < rank,
        "Dimension {} is out of bounds for tensor with rank {}",
        dim,
        rank);
    // The kernel divides the volume by the padded width, which is zero for an empty tensor.
    TT_FATAL(
        softmax_output.logical_volume() > 0,
        "SoftmaxBackward: softmax_output must be non-empty, got shape {}",
        softmax_output.logical_shape());
    const int32_t last_dim = rank - 1;
    const auto dtype = softmax_output.dtype();
    if (normalized_dim == last_dim && kernel_supports(dtype)) {
        return ttnn::prim::ttml_softmax_backward(
            softmax_output, grad, static_cast<uint32_t>(last_dim), sub_core_grids, preallocated_output);
    }

    // The composite. Its intermediates live in DRAM, so a sharded input's shard spec never has to fit a transposed
    // shape.
    TT_FATAL(
        kernel_supports(dtype) || dtype == ttnn::DataType::BFLOAT8_B,
        "SoftmaxBackward: supports BFLOAT16, FLOAT32 and BFLOAT8_B, got {}",
        enchantum::to_string(dtype));
    TT_FATAL(
        grad.dtype() == dtype,
        "SoftmaxBackward: softmax_output and grad must have the same dtype, got {} and {}",
        enchantum::to_string(dtype),
        enchantum::to_string(grad.dtype()));
    if (preallocated_output.has_value()) {
        ops::softmax_backward::device::check_preallocated_output(*preallocated_output, softmax_output);
    }
    const auto compute_dtype = kernel_supports(dtype) ? dtype : ttnn::DataType::BFLOAT16;
    const auto to_kernel_input = [&](const ttnn::Tensor& tensor) {
        const auto cast =
            tensor.dtype() == compute_dtype ? tensor : ttnn::typecast(tensor, compute_dtype, ttnn::DRAM_MEMORY_CONFIG);
        return normalized_dim == last_dim ? cast
                                          : ttnn::transpose(cast, normalized_dim, last_dim, ttnn::DRAM_MEMORY_CONFIG);
    };
    auto result = ttnn::prim::ttml_softmax_backward(
        to_kernel_input(softmax_output), to_kernel_input(grad), static_cast<uint32_t>(last_dim), sub_core_grids);
    if (normalized_dim != last_dim) {
        result = ttnn::transpose(result, normalized_dim, last_dim, ttnn::DRAM_MEMORY_CONFIG);
    }

    if (preallocated_output.has_value()) {
        return result.dtype() == dtype ? ttnn::copy(result, *preallocated_output)
                                       : ttnn::typecast(result, dtype, std::nullopt, preallocated_output);
    }
    if (result.dtype() != dtype) {
        return ttnn::typecast(result, dtype, softmax_output.memory_config());
    }
    return result.memory_config() == softmax_output.memory_config()
               ? result
               : ttnn::to_memory_config(result, softmax_output.memory_config());
}

}  // namespace ttml::metal
