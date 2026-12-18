// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// All three ops accept tensors of any rank >= 1. On a device mesh, `dim`, `start`, `end` and `sizes` apply to each
// device's local (per-shard) shape: concatenating, slicing or splitting along a sharded dim works shard by shard and
// keeps the `Shard(d)` placement label, so gathering yields per-shard interleaving ([A_0|B_0|A_1|B_1...]); a global
// concat, slice or split along a sharded dim needs a gather first. A negative `dim` counts from the end; negative
// (Python-style) `start` and `end` are rejected with `std::invalid_argument` (`ValueError` in Python).

// Concatenates tensors along `dim`. All inputs must share rank and every dimension other than `dim`. Backward hands
// each input that requires a gradient its slice of the output gradient.
autograd::TensorPtr concat(const std::vector<autograd::TensorPtr>& tensors, int32_t dim);

// Elements [start, end) of a tensor along `dim`. Backward places the gradient at [start, end) of a zero gradient of
// the input's shape, in the gradient's layout, memory config (DRAM interleaved if the gradient is sharded, since a
// sharded config does not carry over to a differently-shaped tensor) and mesh placement.
autograd::TensorPtr slice(const autograd::TensorPtr& tensor, int32_t dim, int32_t start, int32_t end);

// Splits `tensor` (rank >= 1) along `dim` into contiguous chunks whose extents are given by `sizes`.
// Every entry of `sizes` must be positive and the entries must sum exactly to `tensor`'s extent along `dim` (negative
// `dim` counts from the end). Invalid arguments throw `std::invalid_argument` (`ValueError` in Python).
//
// Backward concatenates the chunks' gradients along `dim` into the input gradient, with zeros for any chunk whose
// gradient is not initialized. The input gradient takes:
// - layout and memory config from the first chunk that has a gradient, except that the memory config falls back to
//   DRAM interleaved if any chunk gradient is sharded (as in `slice` backward);
// - dtype FLOAT32 if any chunk gradient is FLOAT32, otherwise BFLOAT16. A BFLOAT16 input can therefore get a FLOAT32
//   gradient, unlike the equivalent chain of `slice`s. A chunk gradient in any other dtype throws
//   `std::invalid_argument`;
// - the mesh placement that `ttnn::concat` derives from all the parts. The zero chunks copy the first chunk
//   gradient's placement, so chunk gradients that share a placement keep it.
// With a single chunk there is no concat: its gradient passes straight through to the input.
std::vector<autograd::TensorPtr> split(
    const autograd::TensorPtr& tensor, const std::vector<int32_t>& sizes, int32_t dim);

}  // namespace ttml::ops
