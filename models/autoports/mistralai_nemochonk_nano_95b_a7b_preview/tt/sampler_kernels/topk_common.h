// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK) merge helpers shared by topk_writer3.cpp (BRISC) and topk_reader3.cpp
// (NCRISC). Packed entries: key << 16 | (0xFFFF - position), sorted descending; equal keys keep the lower position.
#pragma once
#include <cstdint>

namespace tk {
constexpr uint32_t A = 64, TILE = 2048, K = 32;
constexpr uint32_t CB_IN = 0, CB_S = 1, CB_OUT = 2, CB_STAGE = 3, CB_LAND = 4, CB_MSCR = 5;
// merge scratch (CB_MSCR, 3 pages): group chunks [0, 4096), output staging [4096, 4352), mailboxes below
constexpr uint32_t MB_NC = 4608;  // NCRISC -> BRISC: K packed words, then the count
constexpr uint32_t MB_BR = 4864;  // BRISC -> NCRISC: K group tiles, then T

FORCE_INLINE uint32_t key(uint32_t b) {
    if ((b & 0x7FFFu) == 0) {
        return 0x8000u;
    }
    return (b & 0x8000u) ? (0xFFFFu - b) : (b | 0x8000u);
}
FORCE_INLINE uint32_t unkey(uint32_t k) {
    if (k == 0x8000u) {
        return 0;
    }
    return (k & 0x8000u) ? (k & 0x7FFFu) : (0xFFFFu - k);
}
FORCE_INLINE uint32_t elem_off(uint32_t r, uint32_t c) {  // bf16 / uint16 tile
    return ((((r >> 4) * 2 + (c >> 4)) * 256) + (r & 15) * 16 + (c & 15)) * 2;
}
FORCE_INLINE void barrier() { asm volatile("fence" ::: "memory"); }

FORCE_INLINE void insert(uint32_t* best, uint32_t& cnt, uint32_t v) {
    if (cnt == K && v <= best[K - 1]) {
        return;
    }
    uint32_t i = cnt < K ? cnt++ : K - 1;
    while (i > 0 && best[i - 1] < v) {
        best[i] = best[i - 1];
        --i;
    }
    best[i] = v;
}

// best K of two descending lists (na, nb entries) -> out; returns the count
FORCE_INLINE uint32_t merge(const uint32_t* a, uint32_t na, const uint32_t* b, uint32_t nb, uint32_t* out) {
    uint32_t i = 0, j = 0, o = 0;
    while (o < K && (i < na || j < nb)) {
        if (j >= nb || (i < na && a[i] >= b[j])) {
            out[o++] = a[i++];
        } else {
            out[o++] = b[j++];
        }
    }
    return o;
}

// group select over key-pair words [q0, q1) of the landing area (keys of positions 2q, 2q + 1)
FORCE_INLINE void select_pairs(const uint32_t* kw, uint32_t q0, uint32_t q1, uint32_t* best, uint32_t& cnt) {
    uint32_t thr_key = 0;
    for (uint32_t q = q0; q < q1; ++q) {
        const uint32_t w = kw[q];
        const uint32_t k0 = w & 0xFFFFu, k1 = w >> 16;
        if (cnt == K && k0 < thr_key && k1 < thr_key) {
            continue;
        }
        insert(best, cnt, (k0 << 16) | (0xFFFFu - 2 * q));
        insert(best, cnt, (k1 << 16) | (0xFFFFu - (2 * q + 1)));
        if (cnt == K) {
            thr_key = best[K - 1] >> 16;
        }
    }
}

// top-K over the values with key >= T of groups [g0, g1): group q's row r sits in scratch chunks (q * 2 + h) * A
FORCE_INLINE void top_runs(uint32_t scr, uint32_t r, const uint32_t* tile, uint32_t g0, uint32_t g1, uint32_t T,
                           uint32_t* top, uint32_t& tc) {
    const uint32_t ro = elem_off(r, 0) & (A - 1);
    for (uint32_t q = g0; q < g1; ++q) {
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t* run = reinterpret_cast<const uint32_t*>(scr + (q * 2 + h) * A + ro);
            const uint32_t base = tile[q] * 32 + 16 * h;
            for (uint32_t e = 0; e < 8; ++e) {
                const uint32_t w = run[e];
                const uint32_t k0 = key(w & 0xFFFFu), k1 = key(w >> 16);
                if (k0 >= T) {
                    insert(top, tc, (k0 << 16) | (0xFFFFu - (base + 2 * e)));
                }
                if (k1 >= T) {
                    insert(top, tc, (k1 << 16) | (0xFFFFu - (base + 2 * e + 1)));
                }
            }
        }
    }
}

// group q's row r (two 64 B chunks) from the logits in DRAM into the scratch
template <typename AddrGen>
FORCE_INLINE void read_groups(const AddrGen& lg, uint32_t scr, uint32_t r, const uint32_t* tile, uint32_t g0,
                              uint32_t g1) {
    for (uint32_t q = g0; q < g1; ++q) {
        for (uint32_t h = 0; h < 2; ++h) {
            noc_async_read(lg.get_noc_addr(tile[q], elem_off(r, 16 * h) & ~(A - 1)), scr + (q * 2 + h) * A, A);
        }
    }
}
}  // namespace tk
