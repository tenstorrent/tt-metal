// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace sol_work {

// Balanced cyclic Q-block partitioning across the `g_size` cores of a head group.
//
// Core `g_idx` in [0, g_size) owns local Q blocks `qb = g_idx, g_idx + g_size, ... < nb`,
// split evenly across `n_passes` passes. Cyclic assignment keeps dense_prefix_queries,
// heavy_rows, and per-cluster density skew uniformly balanced across all `g_size` cores.

inline uint32_t compute_head_n_passes(uint32_t nb, uint32_t g_size, uint32_t resident_slots) {
    if (nb == 0u || g_size == 0u) {
        return 0u;
    }
    const uint32_t max_q_group = (nb + g_size - 1u) / g_size;
    return (max_q_group + resident_slots - 1u) / resident_slots;
}

inline uint32_t compute_core_total_q(
    uint32_t nb, uint32_t g_idx, uint32_t g_size, uint32_t /*n_passes*/, uint32_t /*waves_per_pass*/) {
    if (nb == 0u || g_size == 0u || g_idx >= g_size || g_idx >= nb) {
        return 0u;
    }
    return 1u + (nb - 1u - g_idx) / g_size;
}

inline uint32_t compute_pass_q_count(
    uint32_t nb, uint32_t g_idx, uint32_t g_size, uint32_t n_passes, uint32_t /*waves_per_pass*/, uint32_t pass) {
    const uint32_t q_count = compute_core_total_q(nb, g_idx, g_size, n_passes, 1u);
    if (q_count == 0u || n_passes == 0u) {
        return 0u;
    }
    const uint32_t p_start = (pass * q_count) / n_passes;
    const uint32_t p_end = ((pass + 1u) * q_count) / n_passes;
    return p_end - p_start;
}

inline uint32_t build_pass_qbs(
    uint32_t nb,
    uint32_t g_idx,
    uint32_t g_size,
    uint32_t n_passes,
    uint32_t /*waves_per_pass*/,
    uint32_t pass,
    uint16_t* out_qbs) {
    const uint32_t q_count = compute_core_total_q(nb, g_idx, g_size, n_passes, 1u);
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
