// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/experimental/ozaki_matmul/device/ozaki_common.hpp"

namespace ttnn::experimental {

// Slices a FLOAT32 TILE tensor B into an exact-FP32 Ozaki distinct-slice BFLOAT16 TILE stack
// with exact power-of-two per-column scales folded into every slice. Run once on static weights
// before ozaki_matmul.
//   - transpose_b == false: input [..., K, N] -> output [..., num_slices_b * round_up(K, 32), N]
//   - transpose_b == true:  input [..., N, K] -> output [..., num_slices_b * round_up(K, 32), N]
ttnn::Tensor ozaki_slice_weight(
    const ttnn::Tensor& weight_tensor,
    uint32_t num_slices_b = operations::experimental::ozaki_matmul::kDefaultNumSlicesB,
    bool transpose_b = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

// Exact-FP32 Ozaki-scheme matrix multiplication on Blackhole:
//   Y = act(op(A) @ op(B) [+ bias]) [+ residual]
// A is [..., M, K] FLOAT32 TILE (or [..., K, M] when transpose_a == true), packer-sliced
// on-the-fly into bfp8_b 7-bit slices.
// B is either:
//   - a pre-sliced BFLOAT16 TILE stack from ozaki_slice_weight ([..., num_slices_b * K_padded, N]), or
//   - a dynamic FLOAT32 TILE tensor ([..., K, N], or [..., N, K] when transpose_b == true),
//     which is sliced on-device automatically.
// Optional bias is FLOAT32 TILE of shape [N], [..., 1, N], or [..., 32, N], where the 32-row
// form is a pre-broadcast row bias whose 32 rows must be identical (added to every M tile
// without on-device row broadcasting).
ttnn::Tensor ozaki_matmul(
    const ttnn::Tensor& input_tensor,
    const ttnn::Tensor& weight_tensor,
    const std::optional<ttnn::Tensor>& bias_tensor = std::nullopt,
    const std::optional<ttnn::Tensor>& residual_tensor = std::nullopt,
    const std::optional<std::string>& activation = std::nullopt,
    uint32_t num_slices_a = operations::experimental::ozaki_matmul::kDefaultNumSlicesA,
    uint32_t num_slices_b = operations::experimental::ozaki_matmul::kDefaultNumSlicesB,
    uint32_t max_bit_sum = operations::experimental::ozaki_matmul::kDefaultMaxBitSum,
    std::optional<bool> b_is_presliced = std::nullopt,
    bool transpose_a = false,
    bool transpose_b = false,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<CoreRangeSet>& sub_core_grids = std::nullopt);

}  // namespace ttnn::experimental
