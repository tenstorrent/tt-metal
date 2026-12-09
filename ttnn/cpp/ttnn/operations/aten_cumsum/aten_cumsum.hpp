// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// Inclusive scan of x along dim: torch.cumsum (op="sum") or torch.cumprod (op="prod"), torch's dtype= semantics.
//
//   x              tiled, interleaved (DRAM or L1), float32 / bfloat16 / int32 (the holder of src)
//   dim            -rank <= dim < rank
//   op             "sum" or "prod"
//   src            x's torch dtype name (float32, bfloat16, bool, int64, int32, int16, int8, uint8); default: x's
//                  holder names itself
//   dtype          the result's torch dtype name (float32, bfloat16, int64, int32, int16, int8, uint8); default:
//                  src for float src, else int64
//   memory_config  the output's placement, interleaved; default DRAM
//   output_tensor  preallocated output matching the spec the op would allocate; must not share x's buffer
//
// Contract violations throw std::invalid_argument (ValueError); a non-tile x throws UnsupportedAxisValue.
Tensor aten_cumsum(
    const Tensor& x,
    int64_t dim,
    const std::string& op = "sum",
    const std::optional<std::string>& src = std::nullopt,
    const std::optional<std::string>& dtype = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
