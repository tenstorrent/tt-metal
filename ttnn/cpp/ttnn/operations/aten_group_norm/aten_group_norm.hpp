// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// torch's native_group_norm(x, weight, bias, N, C, HxW, group, eps) on device: (out, mean, rstd).
//
//   x                 bfloat16 | float32, TILE, interleaved DRAM or L1. memory_format "contiguous": x has torch's
//                     shape (N, C, *) of rank >= 2 with prod(*) = HxW; "channels_last": x is (N, 1, HxW, C)
//   weight, bias      None or (C,) TILE tensors of x's dtype
//   return_stats      True: mean / rstd, (N, group) TILE of x's dtype; False: (out, None, None)
//   memory_config     where the outputs go (DRAM interleaved by default)
//   output_tensors    preallocated (out, mean, rstd), each None or a tensor of exactly the spec the op allocates
//
// Malformed calls throw std::invalid_argument (ValueError); a weight / bias dtype other than x's and inputs outside
// SUPPORTED throw UnsupportedAxisValue.
std::tuple<Tensor, std::optional<Tensor>, std::optional<Tensor>> aten_group_norm(
    const Tensor& x,
    const std::optional<Tensor>& weight,
    const std::optional<Tensor>& bias,
    int64_t num_samples,
    int64_t channels,
    int64_t hxw,
    int64_t group,
    double eps,
    bool return_stats = true,
    const std::string& memory_format = "contiguous",
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt);

}  // namespace ttnn
