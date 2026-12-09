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

// (values, indices) = torch.sort(x, dim, descending, stable=True) for mode "sort", torch.topk(x, k, dim, largest,
// sorted) for mode "topk". values: x's dtype; indices: int32. TILE, interleaved (memory_config, default DRAM).
// output_tensors: optional preallocated {values, indices}, each matching the spec the op would allocate.
// Refusals: std::invalid_argument (Python ValueError) for malformed calls, UnsupportedAxisValue for layout != TILE.
std::tuple<Tensor, Tensor> aten_sort(
    const Tensor& x,
    const std::string& mode,
    int32_t dim = -1,
    std::optional<int64_t> k = std::nullopt,
    bool descending = false,
    bool largest = true,
    bool sorted = true,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt);

}  // namespace ttnn
