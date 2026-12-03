// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn::bringup::ds41 {

// strip_major (required: true): block_max [.., S NB / 8, 256] bf16 ROW_MAJOR -> output_tensor [.., 32 S, NB] bf16
// (required), a transpose of each strip, the first n blocks (rounded up to 8). The reduce (strip_major false: fp32
// [.., R, NI] -> bf16 maxes of `factor` columns) was removed by deepseek_v41_flash_d_p CU.2 (INDEXER_BMAX_COMPUTE=off
// only; bringup/REMOVED.md there).
// max_grid: a CoreCoord (an (x, y) pair converts) capping the worker grid.
// Exactly one of n (a runtime value) and n_tensor ([1] uint32 ROW_MAJOR DRAM, read on the device).
Tensor block_max_bf16(
    const Tensor& block_max,
    std::optional<uint32_t> n = std::nullopt,
    const std::optional<Tensor>& n_tensor = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<CoreCoord>& max_grid = std::nullopt,
    bool strip_major = false);

}  // namespace ttnn::bringup::ds41
