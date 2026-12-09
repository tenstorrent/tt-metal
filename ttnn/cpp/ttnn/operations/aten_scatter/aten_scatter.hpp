// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "device/aten_scatter_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// PyTorch's index-driven in-place writes (index_copy_ / scatter_ and their reduce forms): write src into x in place
// at the positions the index names along dim, and return x itself.
//
//   x              device tensor, TILE, bfloat16 / float32 / int32, interleaved; written in place
//   dim            the indexed dim, negative counts from the end
//   index          int32, TILE, interleaved; 1-D for index_copy, x's rank for scatter
//   src            a tensor of x's dtype, or a Python bool / int / float
//   mode           "index_copy" | "scatter"
//   reduce         None | "sum" | "prod" | "mean" | "amax" | "amin"
//   include_self   with a reduce: x's own value is a term
//   memory_config  None or x's own
//   output_tensor  preallocated output: x itself (the op writes x where it is)
//
// Contract violations throw std::invalid_argument (ValueError); a non-TILE layout throws UnsupportedAxisValue.
Tensor aten_scatter(
    const Tensor& x,
    int64_t dim,
    const Tensor& index,
    const operations::aten_scatter::AtenScatterSource& src,
    const std::string& mode,
    const std::optional<std::string>& reduce = std::nullopt,
    bool include_self = true,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
