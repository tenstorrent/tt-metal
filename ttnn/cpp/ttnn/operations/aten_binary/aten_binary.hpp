// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch.add / sub / mul / div on device with torch's CPU results:
//   add: a + alpha * b    sub: a - alpha * b    mul: a * b    div: a / b
//
//   a              tiled (32 x 32), float32 / bfloat16 / int32, interleaved
//   b              a tensor right-aligned broadcastable to a (same dtype and layout), or a Python number
//   op             "add", "sub", "mul" or "div" (int32 div is refused)
//   alpha          add / sub only; int32 needs an integral alpha
//   memory_config  output placement (default DRAM interleaved); sharded is refused
//   output_tensor  preallocated output matching the spec the op would allocate; may alias a or b
//
// Contract errors throw std::invalid_argument (ValueError); support refusals throw
// operations::aten_binary::UnsupportedAxisValue.
Tensor aten_binary(
    const Tensor& a,
    const std::variant<Tensor, int64_t, double>& b,
    const std::string& op,
    const std::variant<int64_t, double>& alpha = int64_t{1},
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
