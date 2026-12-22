// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace sol_work {

// Balanced wave-contiguous Q-block partitioning across the `g_size` cores of a head group.
//
// Partitions [0, nb) into `total_subchunks = n_passes * waves_per_pass * g_size` contiguous
// subchunks of balanced sizes (floor/ceil), and assigns subchunk `s = w * g_size + g_idx` to
// core `g_idx` in wave `w`. All cores of a head group share identical `(g_size, n_passes, waves_per_pass)`,
// guaranteeing an exact bijection onto [0, nb) with zero duplicates, zero gaps, exact ceil(nb / g_size)
// max blocks per core, and 100% contiguous Q-blocks inside every pass when `waves_per_pass == 1`.

inline uint32_t wave_lo(uint32_t s, uint32_t nb, uint32_t total_subchunks) {
    return (s * nb) / total_subchunks;
}

inline uint32_t wave_hi(uint32_t s, uint32_t nb, uint32_t total_subchunks) {
    return ((s + 1u) * nb) / total_subchunks;
}

inline uint32_t compute_head_n_passes(uint32_t nb, uint32_t g_size, uint32_t resident_slots) {
    if (nb == 0u || g_size == 0u) {
        return 0u;
    }
    const uint32_t max_q_group = (nb + g_size - 1u) / g_size;
    return (max_q_group + resident_slots - 1u) / resident_slots;
}

inline uint32_t compute_core_total_q(
    uint32_t nb, uint32_t g_idx, uint32_t g_size, uint32_t n_passes, uint32_t waves_per_pass) {
    if (n_passes == 0u || g_idx >= g_size) {
        return 0u;
    }
    const uint32_t total_subchunks = n_passes * waves_per_pass * g_size;
    uint32_t total_q = 0u;
    const uint32_t n_waves = n_passes * waves_per_pass;
    for (uint32_t w = 0; w < n_waves; ++w) {
        const uint32_t s = w * g_size + g_idx;
        total_q += wave_hi(s, nb, total_subchunks) - wave_lo(s, nb, total_subchunks);
    }
    return total_q;
}

inline uint32_t compute_pass_q_count(
    uint32_t nb, uint32_t g_idx, uint32_t g_size, uint32_t n_passes, uint32_t waves_per_pass, uint32_t pass) {
    const uint32_t total_subchunks = n_passes * waves_per_pass * g_size;
    uint32_t n_res = 0u;
    const uint32_t w0 = pass * waves_per_pass;
    for (uint32_t kw = 0; kw < waves_per_pass; ++kw) {
        const uint32_t s = (w0 + kw) * g_size + g_idx;
        n_res += wave_hi(s, nb, total_subchunks) - wave_lo(s, nb, total_subchunks);
    }
    return n_res;
}

inline uint32_t build_pass_qbs(
    uint32_t nb,
    uint32_t g_idx,
    uint32_t g_size,
    uint32_t n_passes,
    uint32_t waves_per_pass,
    uint32_t pass,
    uint16_t* out_qbs) {
    const uint32_t total_subchunks = n_passes * waves_per_pass * g_size;
    uint32_t n_res = 0u;
    const uint32_t w0 = pass * waves_per_pass;
    for (uint32_t kw = 0; kw < waves_per_pass; ++kw) {
        const uint32_t s = (w0 + kw) * g_size + g_idx;
        const uint32_t lo = wave_lo(s, nb, total_subchunks);
        const uint32_t hi = wave_hi(s, nb, total_subchunks);
        for (uint32_t qb = lo; qb < hi; ++qb) {
            out_qbs[n_res++] = static_cast<uint16_t>(qb);
        }
    }
    return n_res;
}

}  // namespace sol_work
