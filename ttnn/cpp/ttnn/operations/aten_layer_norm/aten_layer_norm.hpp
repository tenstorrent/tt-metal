// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch.native_layer_norm(x, normalized_shape, weight, bias, eps) -> (out, mean, rstd), ATen (GPU) semantics;
// stats=false: torch.layer_norm -> (out, nullopt, nullopt).
//
//   x                  device tensor, TILE, bfloat16 or float32, interleaved (DRAM or L1)
//   normalized_shape   the last k dims of x (k >= 1, no zero dim)
//   weight, bias       optional, shape normalized_shape, x's dtype and layout, on x's device
//   eps                per-call scalar; changing it reuses the cached program
//   stats              native_layer_norm (mean / rstd) vs layer_norm
//   memory_config      interleaved placement of every output (default DRAM interleaved)
//   output_tensors     preallocated outputs in return order (out, mean, rstd), each optional; nullopt = allocate
//
// out: x's shape and dtype, TILE. mean / rstd: x.shape[:-k] + [1] * k, float32, TILE. Malformed calls throw
// std::invalid_argument (ValueError); calls outside the support contract throw
// operations::aten_layer_norm::UnsupportedAxisValue.
std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>> aten_layer_norm(
    const Tensor& x,
    const std::vector<int64_t>& normalized_shape,
    const std::optional<Tensor>& weight = std::nullopt,
    const std::optional<Tensor>& bias = std::nullopt,
    double eps = 1e-5,
    bool stats = true,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt);

}  // namespace ttnn
