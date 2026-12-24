// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace sol_work {

// Compact per-pass Q-block descriptor packed into 2 uint32 runtime-arg words:
//   w0 = (head & 0xFFFFu) | ((n_res & 0xFFFFu) << 16u)
//   w1 = (q0   & 0xFFFFu) | ((q_step & 0xFFFFu) << 16u)
// Emits pass_qbs[i] = q0 + i * q_step for i in [0, n_res) with zero integer division on device.
//
// Fallback cyclic helpers are used only when a core has > kMaxDirectPasses passes (e.g. tiny grids
// with num_cores < NH where one core iterates many heads).

constexpr uint32_t kMaxDirectPasses = 16u;

inline constexpr uint32_t pack_pass_w0(uint32_t head, uint32_t n_res) {
    return (head & 0xFFFFu) | ((n_res & 0xFFFFu) << 16u);
}

inline constexpr uint32_t pack_pass_w1(uint32_t q0, uint32_t q_step) {
    return (q0 & 0xFFFFu) | ((q_step & 0xFFFFu) << 16u);
}

inline uint32_t compute_head_n_passes(uint32_t nb, uint32_t g_size, uint32_t resident_slots) {
    if (nb == 0u || g_size == 0u) {
        return 0u;
    }
    const uint32_t max_q_group = (nb + g_size - 1u) / g_size;
    return (max_q_group + resident_slots - 1u) / resident_slots;
}

inline uint32_t compute_core_total_q(uint32_t nb, uint32_t g_idx, uint32_t g_size) {
    if (nb == 0u || g_size == 0u || g_idx >= g_size || g_idx >= nb) {
        return 0u;
    }
    return 1u + (nb - 1u - g_idx) / g_size;
}

inline uint32_t build_pass_qbs_direct(uint32_t w0, uint32_t w1, uint32_t& out_head, uint16_t* out_qbs) {
    out_head = w0 & 0xFFFFu;
    const uint32_t n_res = w0 >> 16u;
    const uint32_t q0 = w1 & 0xFFFFu;
    const uint32_t q_step = w1 >> 16u;
    for (uint32_t i = 0u; i < n_res; ++i) {
        out_qbs[i] = static_cast<uint16_t>(q0 + i * q_step);
    }
    return n_res;
}

inline uint32_t build_pass_qbs_cyclic(
    uint32_t q_count, uint32_t g_idx, uint32_t g_size, uint32_t n_passes, uint32_t pass, uint16_t* out_qbs) {
    if (q_count == 0u || n_passes == 0u) {
        return 0u;
    }
    const uint32_t p_start = (pass * q_count) / n_passes;
    const uint32_t p_end = ((pass + 1u) * q_count) / n_passes;
    uint32_t n_res = 0u;
    for (uint32_t i = p_start; i < p_end; ++i) {
        out_qbs[n_res++] = static_cast<uint16_t>(g_idx + i * g_size);
    }
    return n_res;
}

}  // namespace sol_work
