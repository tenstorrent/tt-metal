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

// Dynamic work queue (dyn_work mode).
// A team of team_k consecutive cores (one K/V multicast sub-group, or a single core) takes one item at a time.
// An item is a contiguous Q-block range [lo, hi) of one head; team member j computes lo + j, lo + j + team_k, ...
// so the team's exact-block union stays local while its members get near-equal shares.
// Per head, items are laid out as n_a items of w_a blocks covering [0, n_a * w_a), then n_b near-equal items
// covering the rest of the head. The queue runs all heads' A items first (head-major), then all B items, so the
// smaller B items land at the end of the queue and even out the tail.
// The descriptor handed from Reader to Compute/Writer is the same 2-word pass descriptor as the direct mode;
// kDynSentinel in w0 ends the core's work.
constexpr uint32_t kDynSentinel = 0xFFFFFFFFu;

struct DynQueueParams {
    uint32_t nb;
    uint32_t team_k;
    uint32_t n_a;
    uint32_t w_a;
    uint32_t n_b;
    uint32_t total_items;
};

inline void dyn_item_to_pass(
    const DynQueueParams& qp, uint32_t NH, uint32_t item, uint32_t member, uint32_t& w0, uint32_t& w1) {
    const uint32_t items_a = NH * qp.n_a;
    uint32_t head = 0u;
    uint32_t lo = 0u;
    uint32_t hi = 0u;
    if (item < items_a) {
        head = item / qp.n_a;
        lo = (item - head * qp.n_a) * qp.w_a;
        hi = lo + qp.w_a;
    } else {
        const uint32_t ib = item - items_a;
        head = ib / qp.n_b;
        const uint32_t r = ib - head * qp.n_b;
        const uint32_t base = qp.n_a * qp.w_a;
        const uint32_t span = qp.nb - base;
        lo = base + (r * span) / qp.n_b;
        hi = base + ((r + 1u) * span) / qp.n_b;
    }
    const uint32_t len = hi - lo;
    const uint32_t n_res = (len > member) ? (len - member + qp.team_k - 1u) / qp.team_k : 0u;
    w0 = pack_pass_w0(head, n_res);
    w1 = pack_pass_w1(lo + member, qp.team_k);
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
