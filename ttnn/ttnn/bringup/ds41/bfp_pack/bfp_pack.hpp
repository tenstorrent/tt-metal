// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::bringup::ds41 {

// ckv [1, 1, n, 512] bf16 TILE -> rows [row0, row0 + n) of `rows` ([.., R, 320] uint8 ROW_MAJOR bfloat4_b records, or
// 576 B bfloat8_b records, or with `blocks` [.., R / 32, BLOCK_BYTES] bfloat8_b window blocks), rounded to nearest
// even; written in place. `rounded`: also returns the rounded values as a new bf16 TILE tensor of ckv's shape (else
// nullopt). `prefix`: a second bf16 TILE input whose rows go first. `compact`: the cores as merged rectangles and
// every split from common args. `max_grid`: the cores from the rectangle (0, 0) .. max_grid - 1.
std::optional<Tensor> ckv_bfp4(
    const Tensor& ckv,
    const Tensor& rows,
    uint32_t row0,
    bool rounded,
    const std::optional<DataType>& dtype,
    bool blocks,
    const std::optional<MemoryConfig>& memory_config,
    const std::optional<Tensor>& prefix,
    bool compact,
    const std::optional<CoreCoord>& max_grid);

// x bf16 TILE -> its values rounded to nearest even onto the bfloat4_b / bfloat8_b grid, as a new TILE tensor of x's
// shape, or written in place into `out` (TILE, dtype, x's width) at row `row0` (a multiple of 32); returns that tensor.
Tensor bfp_round(
    const Tensor& x,
    const std::optional<DataType>& dtype,
    const std::optional<Tensor>& out,
    uint32_t row0,
    const std::optional<MemoryConfig>& memory_config,
    bool compact,
    const std::optional<CoreCoord>& max_grid);

}  // namespace ttnn::bringup::ds41
