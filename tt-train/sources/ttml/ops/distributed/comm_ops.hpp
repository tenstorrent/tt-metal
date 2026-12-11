// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "autograd/tensor.hpp"
#include "ttnn_fixed/distributed/ttnn_ops.hpp"

namespace ttml::ops::distributed {
// A collective's backward depends on whether the gradient arriving at its output is a partial sum still to be added up
// across ranks. A tensor's label cannot say that, since a placement is only Replicate or Shard
// (https://github.com/tenstorrent/tt-metal/issues/62347), so the caller says it: `noop_backward` for all_reduce and
// `grad_output_type` for all_gather.
enum class GradOutputType { REPLICATED, SHARDED };

// dim: tensor dimension to scatter/gather/reduce across (which tensor dimension will change after the operation)
// cluster_axis: mesh device shape axis to scatter/gather/reduce across (which parts of the tensor participate in the
// operation), default is none (all axes)
autograd::TensorPtr reduce_scatter(
    const autograd::TensorPtr& tensor, const int dim, const std::optional<uint32_t> cluster_axis = std::nullopt);
autograd::TensorPtr scatter(
    const autograd::TensorPtr& tensor, const int dim, const std::optional<uint32_t> cluster_axis = std::nullopt);
autograd::TensorPtr all_reduce(
    const autograd::TensorPtr& tensor,
    const bool noop_backward = false,
    const std::optional<uint32_t> cluster_axis = std::nullopt);
autograd::TensorPtr all_gather(
    const autograd::TensorPtr& tensor,
    const int dim,
    const std::optional<uint32_t> cluster_axis = std::nullopt,
    const GradOutputType grad_output_type = GradOutputType::SHARDED);
// This device's slice along `dim` of a tensor replicated over `cluster_axis`: a local copy, no communication. Its
// backward all-gathers the slices' gradients, so the replicated input gets the full gradient on every device (the
// adjoint of all_gather with GradOutputType::REPLICATED).
autograd::TensorPtr partition(
    const autograd::TensorPtr& tensor, const int dim, const std::optional<uint32_t> cluster_axis = std::nullopt);
autograd::TensorPtr broadcast(
    const autograd::TensorPtr& tensor, const std::optional<uint32_t> cluster_axis = std::nullopt);
autograd::TensorPtr ring_shift(
    const autograd::TensorPtr& tensor,
    const std::optional<uint32_t> cluster_axis = std::nullopt,
    const ttnn_fixed::distributed::RingShiftDirection direction = ttnn_fixed::distributed::RingShiftDirection::Forward);
}  // namespace ttml::ops::distributed
