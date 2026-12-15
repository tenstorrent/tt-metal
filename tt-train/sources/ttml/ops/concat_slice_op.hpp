// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Both ops accept tensors of any rank >= 1. On a device mesh, `dim`, `start` and `end` apply to each device's local
// (per-shard) shape: concatenating or slicing along a sharded dim works shard by shard and keeps the `Shard(d)`
// placement label, so gathering yields per-shard interleaving ([A_0|B_0|A_1|B_1...]); a global concat or slice along a
// sharded dim needs a gather first. A negative `dim` counts from the end; negative (Python-style) `start` and `end`
// are rejected with `std::invalid_argument` (`ValueError` in Python).

// Concatenates tensors along `dim`. All inputs must share rank and every dimension other than `dim`. Backward hands
// each input that requires a gradient its slice of the output gradient.
autograd::TensorPtr concat(const std::vector<autograd::TensorPtr>& tensors, int32_t dim);

// Elements [start, end) of a tensor along `dim`. Backward places the gradient at [start, end) of a zero gradient of
// the input's shape, in the gradient's layout, memory config (DRAM interleaved if the gradient is sharded, since a
// sharded config does not carry over to a differently-shaped tensor) and mesh placement.
autograd::TensorPtr slice(const autograd::TensorPtr& tensor, int32_t dim, int32_t start, int32_t end);

}  // namespace ttml::ops
