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

// torch's `op` over `dims` of x, one fused program per call.
//
//   x               tiled, interleaved; dtype float32 / bfloat16 / int32 (src's holder)
//   dims            the reduced dims (None: every dim); an int d is the one-element list [d]
//   op              sum, mean, prod, amax, amin, max, min, argmax, argmin, all, any
//   keepdim         keep the reduced dims as size 1
//   src             x's torch dtype name (default: the holder's)
//   memory_config   both outputs' placement (default DRAM interleaved)
//   output_tensor   the preallocated output of an op returning one tensor
//   output_tensors  preallocated outputs, in return order
//
// Returns one tensor, or (values, indices) for max / min. Contract errors throw std::invalid_argument
// (ValueError); a layout outside SUPPORTED throws UnsupportedAxisValue.
std::variant<Tensor, std::tuple<Tensor, Tensor>> aten_reduce(
    const Tensor& x,
    const std::optional<std::variant<int32_t, std::vector<int32_t>>>& dims,
    const std::string& op,
    bool keepdim = false,
    const std::optional<std::string>& src = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt);

}  // namespace ttnn
