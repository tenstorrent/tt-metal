// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// Fused all-to-all (sequence-sharded -> head-sharded) + per-head wkv_b2 projection. For the chip at position
// r of its ring along cluster_axis (n chips), with attn_j the input of the chip at position j:
//     out_r[0, h, T*j + t, :] = attn_j[0, H/n*r + h, t, :] @ W[0, H/n*r + h, :, :]
//
//   input_tensor           attn [1, 96, 160, 512] per chip, bfloat16 ROW_MAJOR, DRAM interleaved
//   weight                 W [1, 96, 512, 128] per chip (all heads), bfloat8_b TILE, DRAM interleaved
//   cluster_axis           mesh axis of the 4-chip ring
//   num_links              fabric links per ring direction; must equal the streams per direction
//   compute_kernel_config  default: HiFi2, no fp32 DEST accumulation, exact math
//
// Returns [1, H/n, T*n, V], bfloat8_b TILE, L1 interleaved. Throws UnsupportedAxisValue (SUPPORTED),
// std::invalid_argument (shape contract) and NumLinksNotImplemented (num_links).
Tensor a2a_wkv_b2(
    const Tensor& input_tensor,
    const Tensor& weight,
    uint32_t cluster_axis = 1,
    uint32_t num_links = 2,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt);

}  // namespace ttnn
