// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tuple>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// ATen native_batch_norm: returns (out, save_mean, save_invstd); in training the running stats are updated in place.
//
//   x                          bfloat16 / float32, TILE, interleaved, rank >= 2 (dim 1 = channels)
//   weight, bias               optional (C,) TILE tensors
//   running_mean, running_var  both or neither; required in eval
//   memory_config              placement of all three outputs (default DRAM, interleaved only)
//   output_tensors             preallocated outputs in return order (empty or 3 entries, each may be nullopt)
//
// Malformed calls throw std::invalid_argument (ValueError); a non-TILE x throws UnsupportedAxisValue.
std::tuple<Tensor, Tensor, Tensor> aten_batch_norm(
    const Tensor& x,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& running_mean,
    const std::optional<Tensor>& running_var,
    bool training,
    double momentum,
    double eps,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::vector<std::optional<Tensor>>& output_tensors = {});

}  // namespace ttnn
