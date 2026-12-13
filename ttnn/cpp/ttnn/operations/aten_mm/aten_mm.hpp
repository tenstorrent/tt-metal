// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// C = op(A) @ op(B) (+ bias, a row vector added to every row: F.linear / addmm).
//
//   a                      logical (..., M, K), stored (..., K, M) with transpose_a; bfloat16 or float32, TILE,
//                          DRAM interleaved
//   b                      logical (K, N) or (..., K, N) (stored transposed with transpose_b); a's dtype and layout,
//                          or block float (bfloat8_b / bfloat4_b) against a bfloat16 a: not transposed, K % 32 == 0
//   bias                   optional (N,) / (1, N) row bias of a's dtype and layout, DRAM interleaved
//   compute_kernel_config  default HiFi4, exact math, fp32 DEST accumulation (required), half-sync DEST
//   output_tensor          preallocated output; must match the spec the op allocates; in place is refused
//
// Output: broadcast(lead A, lead B) + (M, N), a.dtype, TILE, DRAM interleaved. Contract violations throw
// std::invalid_argument (ValueError); dtype / layout outside SUPPORTED throw UnsupportedAxisValue.
Tensor aten_mm(
    const Tensor& a,
    const Tensor& b,
    bool transpose_a = false,
    bool transpose_b = false,
    const std::optional<Tensor>& bias = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<std::string>& activation = std::nullopt,
    const std::optional<Tensor>& residual = std::nullopt);

}  // namespace ttnn
