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
//   output_tensor  preallocated output of x's spec: x itself is written in place; another tensor receives x with
//                  the writes applied (x is left as it was), and is returned
//
// Contract violations throw std::invalid_argument (ValueError); a non-TILE layout throws UnsupportedAxisValue; an
// output_tensor of another spec, or sharing the index's or src's buffer, is refused by TT_FATAL.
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

namespace operations::aten_scatter {

// The binding's path for a Python int src outside [-2^63, 2^64), passed as its float value (a C++ caller cannot pass
// such an int): ttnn::aten_scatter's contract checks, then, for an index with elements, a TT_FATAL where the Python
// op's torch conversion of the number raised OverflowError.
Tensor aten_scatter_int_beyond_scalar_range(
    const Tensor& x,
    int64_t dim,
    const Tensor& index,
    const AtenScatterSource& src,
    const std::string& mode,
    const std::optional<std::string>& reduce,
    bool include_self,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& output_tensor);

}  // namespace operations::aten_scatter

}  // namespace ttnn
