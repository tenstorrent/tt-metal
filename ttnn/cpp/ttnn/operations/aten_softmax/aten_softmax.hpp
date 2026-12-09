// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/aten_softmax/device/aten_softmax_device_operation_types.hpp"

namespace ttnn {

// torch's _softmax(x, dim, False) / _safe_softmax(x, dim) / _log_softmax(x, dim, False) on device.
//
//   x              TILE layout, bfloat16 or float32, interleaved (DRAM or L1), rank >= 1
//   dim            -rank <= dim < rank
//   mode           "softmax" | "safe_softmax" | "log_softmax"
//   half_to_float  must be false
//   memory_config  output placement (interleaved); DRAM interleaved by default
//   output_tensor  preallocated output: exactly the spec the op would allocate, not sharing x's buffer
//
// Returns a tensor with x's shape and dtype, TILE layout. Contract errors throw std::invalid_argument
// (ValueError); a dtype / layout outside SUPPORTED throws UnsupportedAxisValue.
Tensor aten_softmax(
    const Tensor& x,
    int64_t dim,
    const std::string& mode = "softmax",
    bool half_to_float = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

// The Python _aten_softmax's private knob overrides (tests pin a regime or a geometry); nullopt derives each.
struct AtenSoftmaxKnobs {
    std::optional<operations::aten_softmax::Regime> regime;
    std::optional<uint32_t> group_size;
    std::optional<uint32_t> chunk_tiles;
    std::optional<uint32_t> block_lines;
    std::optional<uint32_t> rows_per_group;
    std::optional<uint32_t> block_tile_rows;
    std::optional<uint32_t> x_depth;
};

// aten_softmax with the knob overrides (the C++ of _aten_softmax).
Tensor aten_softmax_with_knobs(
    const Tensor& x,
    int64_t dim,
    const std::string& mode,
    bool half_to_float,
    const std::optional<MemoryConfig>& memory_config,
    const AtenSoftmaxKnobs& knobs,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
