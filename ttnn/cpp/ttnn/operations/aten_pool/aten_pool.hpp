// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// The values tensor, or (values, int32 indices) with return_indices.
using AtenPoolResult = std::variant<Tensor, std::tuple<Tensor, Tensor>>;

// PyTorch's pooling over x's last nd dims (nd = 2 or 3) of a channels-first TILE tensor: mode "max", "avg",
// "adaptive_avg" or "adaptive_max". One device program per call.
//
//   kernel_size, stride, padding, dilation, ceil_mode   max / avg geometry (stride absent or empty: kernel_size)
//   count_include_pad, divisor_override                 avg's divisor rule
//   output_size                                         adaptive modes
//   return_indices                                      max modes: also return torch's int32 flat indices
//   memory_config                                       output placement (default DRAM interleaved)
//   output_tensor                                       preallocated values output
//   output_tensors                                      preallocated outputs, in return order (not with output_tensor)
//
// Throws std::invalid_argument (ValueError) for malformed arguments, UnsupportedAxisValue for a non-TILE x and
// FootprintDoesNotFit when one output tile's footprint does not fit L1.
AtenPoolResult aten_pool(
    const Tensor& x,
    const std::string& mode,
    const std::optional<std::vector<int64_t>>& kernel_size = std::nullopt,
    const std::optional<std::vector<int64_t>>& stride = std::nullopt,
    const std::optional<std::vector<int64_t>>& padding = std::nullopt,
    const std::optional<std::vector<int64_t>>& dilation = std::nullopt,
    bool ceil_mode = false,
    bool count_include_pad = true,
    const std::optional<int64_t>& divisor_override = std::nullopt,
    const std::optional<std::vector<int64_t>>& output_size = std::nullopt,
    bool return_indices = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt);

}  // namespace ttnn
