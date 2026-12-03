// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Both ops take rank-4 tensors. On a device mesh, `dim`, `start` and `end` apply to each device's local (per-shard)
// shape: concatenating or slicing along a sharded dim works shard by shard, not on the global tensor. A negative `dim`
// counts from the end; negative (Python-style) `start` and `end` are not supported.

// Concatenates tensors along `dim`. Every other dimension must match. Backward hands each input that requires a
// gradient its slice of the output gradient.
autograd::TensorPtr concat(const std::vector<autograd::TensorPtr>& tensors, int32_t dim);

// Elements [start, end) of a tensor along `dim`. Backward places the gradient at [start, end) of a zero gradient of
// the input's shape, in the gradient's layout, memory config (DRAM interleaved if the gradient is sharded, since a
// sharded config does not carry over to a differently-shaped tensor) and mesh placement.
autograd::TensorPtr slice(const autograd::TensorPtr& tensor, int32_t dim, uint32_t start, uint32_t end);

}  // namespace ttml::ops
