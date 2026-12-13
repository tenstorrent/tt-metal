// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <cstdint>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "common.hpp"

namespace ttnn::prim {

// Which part of a std/var reduction a WelfordReduceDeviceOperation launch performs.
//   Single:    the whole reduction in one program (the default).
//   WideLeaf:  first half of the split-W path for wide tensors with few rows. The row is cut into fixed-size leaves of
//              `leaf_tiles` tiles and each leaf yields its mean (as a high and a low FP32 part) and population variance, written as three FP32 tiles.
//   WideMerge: second half. Merges the leaves of every row with Chan's parallel formula in a fixed order, then
//              applies Bessel's correction, sqrt (std) and the user scalar.
// The leaf size depends on the input shape only, never on the number of cores, so WideLeaf + WideMerge gives the same
// bits on any core grid.
enum class WelfordStage : std::uint8_t { Single, WideLeaf, WideMerge };

struct WelfordReduceParams {
    tt::tt_metal::ReduceOpMath math_op{};
    tt::tt_metal::ReduceOpDim reduce_dim{tt::tt_metal::ReduceOpDim::H};
    float scalar{1.0f};
    tt::tt_metal::MemoryConfig output_mem_config;
    tt::tt_metal::DataType output_dtype{tt::tt_metal::DataType::INVALID};
    ttnn::DeviceComputeKernelConfig compute_kernel_config;
    std::optional<tt::tt_metal::CoreRangeSet> sub_core_grids;
    bool correction{true};
    std::uint32_t reduce_batch_size{1};
    WelfordStage stage{WelfordStage::Single};
    // Tiles per leaf; only meaningful for WideLeaf and WideMerge.
    std::uint32_t leaf_tiles{0};
};

}  // namespace ttnn::prim
