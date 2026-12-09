// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch's elementwise unary `op` on x: x's shape and dtype, TILE, zeros in the output's tile padding.
//
//   x              device tensor, TILE (32 x 32 tiles, default tile padding), interleaved; bfloat16, float32, or
//                  int32 (neg, abs, relu, square only)
//   op             one of neg, abs, relu, square, rsqrt, sqrt, reciprocal, exp, log, sigmoid, silu, tanh, gelu,
//                  gelu_tanh, erf, cos, sin
//   memory_config  output placement, interleaved (default DRAM interleaved)
//   output_tensor  preallocated output matching the spec the op would allocate; it may not share x's memory
//
// Contract violations throw std::invalid_argument (ValueError); a non-TILE x throws UnsupportedAxisValue.
Tensor aten_unary(
    const Tensor& x,
    const std::string& op,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
