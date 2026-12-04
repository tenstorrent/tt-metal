// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// a58 ring2 MoE routing (expert_kernel.ring2_index / ring2_combine): shared layout and the per-call balance plan.
//
// Every SP device holds the expert weights of its own group (global experts s * 32 ...) and of the previous device's
// group (s - 1 mod SP): local slot j < 32 = own expert j, j >= 32 = previous group's expert j - 32; local expert
// g = h * 64 + j. Per call, group q's routed (token, expert) pairs are split at a token tile cut[q]: tokens before the
// cut run on device q (owner), tokens from the cut on device q + 1 (helper). The cuts come from the routing alone
// (identical on every device: the compact routing of all rows is all-gathered), so the owner and the helper agree.
//
// Inputs: R2 [1, 2 HL, N, 32] bf16 TILE: heads 0 .. HL - 1 the top-k expert ids (cols 0 .. K - 1, integers in bf16),
// heads HL .. 2 HL - 1 their routing weights (bf16; routed = weight > 0, as ttnn.gtz). Page of (head h, tile t):
// ids h * T + t, weights (HL + h) * T + t. Faces 16x16 row-major: token i, column k at (i >> 4) * 512 + (i & 15) * 16 + k.
// Tables (uint32): cnt [HL * P, 128] (per (head, chunk): words 0-63 slot counts, 64-71 group counts), ltab [HL * T,
// 128] (per tile: the same counts in the tile's chunk before the tile), lists [HL * P * 64, LMAX], info (below).

#include <cstdint>

#ifndef R2_SP
#define R2_SP 8
#endif
#ifndef R2_K
#define R2_K 6
#endif

// a67: the Blackhole cache invalidate (invalidate_l1_cache: asm("fence"), no memory clobber) as a compiler barrier
// too, so plain (non-volatile) loads of NoC-written L1 cannot move above it
#define R2_SYNC() asm volatile("fence" ::: "memory")

namespace r2 {

constexpr uint32_t ROW_WORDS = 128;  // cnt / ltab page (512 B)
constexpr uint32_t GRP0 = 64;        // first group word in a cnt / ltab row
constexpr uint32_t SLOTS = 64;
// info words: counts [G2], skip [G2], base [G2], then cut_own, cut_prev, total rows, own group, prev group
constexpr uint32_t G2 = IX_HL * SLOTS;
constexpr uint32_t I_COUNTS = 0, I_SKIP = G2, I_BASE = 2 * G2, I_CUTS = 3 * G2;
constexpr uint32_t INFO_WORDS = (3 * G2 + 8 + 15) & ~15u;

// bf16 bits of a small non-negative integer (0 .. 255, exact in bf16) -> the integer
FORCE_INLINE uint32_t bf16_int(uint32_t b) {
    const uint32_t e = (b >> 7) & 0xFF;
    if (e < 127) {
        return 0;
    }
    const uint32_t m = (b & 0x7F) | 0x80;  // 1.mmmmmmm x 2^7
    const uint32_t sh = e - 127;          // 0 .. 7
    return sh >= 7 ? (m << (sh - 7)) : (m >> (7 - sh));
}

FORCE_INLINE bool routed(uint32_t wbits16) { return wbits16 - 1u < 0x7F80u; }  // bf16 > 0, not NaN

constexpr uint32_t CB = IX_T / IX_P, CR = IX_T % IX_P;
FORCE_INLINE uint32_t chunk_of(uint32_t lt) { return lt < CR * (CB + 1) ? lt / (CB + 1) : CR + (lt - CR * (CB + 1)) / CB; }
FORCE_INLINE uint32_t chunk_t0(uint32_t c) { return c * CB + (c < CR ? c : CR); }
FORCE_INLINE uint32_t chunk_nt(uint32_t c) { return CB + (c < CR ? 1 : 0); }

// Ring flow: loads T[q] (pairs of group q); x[q] = pairs of q moved to device q + 1, 0 <= x <= T, the busiest
// device's load T[s] - x[s] + x[s - 1] smallest (binary search on it). Integer, deterministic.
FORCE_INLINE bool flow_feasible(const uint32_t* T, uint32_t m, uint32_t* x) {
    uint32_t X = 0;
    for (uint32_t it = 0; it < 12; ++it) {
        uint32_t prev = X;
        bool ok = true;
        for (uint32_t s = 0; s < R2_SP; ++s) {
            const uint32_t need = T[s] + prev;
            const uint32_t v = need > m ? need - m : 0;
            if (v > T[s]) {
                ok = false;
                break;
            }
            x[s] = v;
            prev = v;
        }
        if (!ok) {
            return false;
        }
        if (x[R2_SP - 1] <= X) {
            return true;
        }
        X = x[R2_SP - 1];
    }
    return false;
}

FORCE_INLINE void flow(const uint32_t* T, uint32_t* x) {
    uint32_t sum = 0, mx = 0;
    for (uint32_t s = 0; s < R2_SP; ++s) {
        sum += T[s];
        mx = T[s] > mx ? T[s] : mx;
    }
    uint32_t lo = (sum + R2_SP - 1) / R2_SP, hi = mx;
    uint32_t tmp[R2_SP];
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (flow_feasible(T, mid, tmp)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (!flow_feasible(T, hi, x)) {
        for (uint32_t s = 0; s < R2_SP; ++s) {
            x[s] = 0;
        }
    }
}

}  // namespace r2
