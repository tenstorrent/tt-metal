// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "autograd/tensor.hpp"

namespace ttml::ops {

autograd::TensorPtr linear_op(
    const autograd::TensorPtr& tensor, const autograd::TensorPtr& weight, const autograd::TensorPtr& bias);

autograd::TensorPtr sharded_weight_linear_op(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    std::optional<uint32_t> cluster_axis = std::nullopt,
    int32_t dim = -2,
    std::optional<ttnn::DataType> reduce_dtype = std::nullopt);

autograd::TensorPtr sharded_input_linear_op(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    std::optional<uint32_t> cluster_axis = std::nullopt);

autograd::TensorPtr sharded_output_linear_op(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    std::optional<uint32_t> cluster_axis = std::nullopt);

void ttnn_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out);

void moreh_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out);

void sharded_weight_linear_backward(
    const autograd::TensorPtr& tensor,
    const autograd::TensorPtr& weight,
    const autograd::TensorPtr& bias,
    const autograd::TensorPtr& out,
    std::optional<uint32_t> cluster_axis,
    int32_t dim,
    uint32_t ring_size,
    std::optional<ttnn::DataType> reduce_dtype = std::nullopt);

}  // namespace ttml::ops
