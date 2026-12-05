// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include "autograd/tensor.hpp"

namespace ttml::ops {

// Splits `tensor` (rank >= 1) along `dim` into contiguous chunks whose extents are given by `sizes`.
// Every entry of `sizes` must be positive and the entries must sum exactly to `tensor`'s extent along `dim` (negative
// `dim` counts from the end). Invalid arguments throw `std::invalid_argument` (`ValueError` in Python).
//
// Backward reconstructs the input gradient with a single `ttnn::concat` along `dim` (preserving the upstream
// gradients' layout, memory config — falling back to DRAM interleaved if any upstream gradient is sharded — and mesh
// placement). Any output chunk whose gradient is not initialized contributes zeros.
//
// On a device mesh, `dim` and `sizes` apply to each device's local (per-shard) shape: splitting along a sharded dim
// works shard by shard and keeps the `Shard(dim)` placement label; gather first for a global split along a sharded dim.
std::vector<autograd::TensorPtr> split(
    const autograd::TensorPtr& tensor, const std::vector<int32_t>& sizes, int32_t dim);

}  // namespace ttml::ops
