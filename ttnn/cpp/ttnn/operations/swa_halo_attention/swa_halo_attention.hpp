// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// MiMo-V2-Flash sliding-window attention (window 128) fused with the SP halo exchange and the update of the slot's
// 128-row KV ring. Per chip, q head h, kv head h // 8, keys k in (p_i - 128, p_i], k >= 0, k < end:
//     out[i, 128h:128h+128] = sum_k e^{s_k - m} v_k / (sum_k e^{s_k - m} + e^{sink_h - m}),  s_k = scale q[h,i].k_k
// Afterwards the ring rows of positions [max(start, end - 128), end) hold their k | v (bfloat8_b) on both SP chips.
// slot / start / end are [1, 1, 1, 1] uint32 device scalars. Returns [1, 1, R, num_q_heads * v_head_dim] bf16.
//
// Refusals: UnsupportedAxisValue (outside SUPPORTED, or the kernel geometry), std::invalid_argument (the shape /
// placement / mesh contract), TT_FATAL (a mismatched or aliasing output_tensor).
Tensor swa_halo_attention(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& key_ring,
    const Tensor& value_ring,
    const Tensor& sink,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    uint32_t num_q_heads = 16,
    uint32_t num_kv_heads = 2,
    uint32_t head_dim = 192,
    uint32_t v_head_dim = 128,
    double scale = 0.07216878364870323,  // 192 ** -0.5
    uint32_t window = 128,
    uint32_t chunk = 5120,
    int64_t cluster_axis = 0,
    int64_t num_links = 2,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
