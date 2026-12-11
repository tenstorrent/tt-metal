// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Concatenates rank-4 tensors along `dim` (negative counts from the end). Every other dimension must match. Backward
// hands each input that requires a gradient its slice of the output gradient.
autograd::TensorPtr concat(const std::vector<autograd::TensorPtr>& tensors, int32_t dim);

// Rows [start, end) of a rank-4 tensor along `dim` (negative counts from the end). Backward places the gradient back
// at [start, end) of a zero gradient of the input's shape.
autograd::TensorPtr slice(const autograd::TensorPtr& tensor, int32_t dim, uint32_t start, uint32_t end);

}  // namespace ttml::ops
