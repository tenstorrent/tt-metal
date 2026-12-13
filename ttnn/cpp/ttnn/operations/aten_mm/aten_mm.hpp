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
//
// Height-sharded mode (an internal contract extension; the torch API is unchanged): A bfloat16, TILE, HEIGHT_SHARDED
// in L1 with shard shape [S, K] on a grid of C cores (either orientation), its rows folded to M_total = lead(A) x M
// with M_total = C x S exactly (no partial last shard), S, M, K and N multiples of 32. Core i of the grid (in the shard
// orientation's order) owns rows [i * S, (i + 1) * S). The residual, if given, must be HEIGHT_SHARDED in L1 on the same
// grid and orientation with shard shape [S, N]; the output is allocated so (a preallocated output must match). B
// bfloat16 (K, N) or stored (N, K) with transpose_b, unbatched, and the bias DRAM interleaved; no transpose_a; the
// activation none or relu. Every operand stays in place (the kernels read the A / residual shards and pack the output
// shard; no copies); B (+ the bias row) is multicast to every core of the grid in chunks. The epilogue rounds once, as
// above.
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
