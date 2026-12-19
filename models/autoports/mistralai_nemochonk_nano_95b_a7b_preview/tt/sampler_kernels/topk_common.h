// SPDX-License-Identifier: Apache-2.0
// Per-chip top-32 (sampler_fast.LocalTopK) merge helpers shared by topk_writer3.cpp (BRISC) and topk_reader3.cpp
// (NCRISC). Packed entries: key << 16 | (0xFFFF - position), sorted descending; equal keys keep the lower position.
#pragma once
#include <cstdint>

namespace tk {
constexpr uint32_t A = 64, TILE = 2048, K = 32;
constexpr uint32_t CB_IN = 0, CB_S = 1, CB_OUT = 2, CB_STAGE = 3, CB_LAND = 4, CB_MSCR = 5;
constexpr uint32_t CB_MBLK = 6;  // TK_MASK: the reader's mask block (32 rows x n words)
// merge scratch (CB_MSCR, 3 pages; 4 with TK_MASK): group chunks [0, 4096), output staging [4096, 4352), mailboxes
// below, TK_MASK mask chunks [6144, 8192)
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

// grammar fold (TK_MASK): mask word of group q's row r (bit c = column c allowed) in 64 B chunks at scr + MK + q * A
constexpr uint32_t MK = 6144;
constexpr uint32_t NEG_INF = 0xFF80u;

// top-K over the values with key >= T of groups [g0, g1): group q's row r sits in scratch chunks (q * 2 + h) * A.
// TK_MASK: mw holds per group the row's mask word; a 0 bit makes that value -inf (unused otherwise).
FORCE_INLINE void top_runs(uint32_t scr, uint32_t r, const uint32_t* tile, uint32_t g0, uint32_t g1, uint32_t T,
                           uint32_t* top, uint32_t& tc, const uint32_t* mw = nullptr) {
    const uint32_t ro = elem_off(r, 0) & (A - 1);
    for (uint32_t q = g0; q < g1; ++q) {
#ifdef TK_MASK
        const uint32_t m = mw[q];
#endif
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t* run = reinterpret_cast<const uint32_t*>(scr + (q * 2 + h) * A + ro);
            const uint32_t base = tile[q] * 32 + 16 * h;
            for (uint32_t e = 0; e < 8; ++e) {
                const uint32_t w = run[e];
#ifdef TK_MASK
                const uint32_t c0 = 16 * h + 2 * e;
                const uint32_t k0 = key(((m >> c0) & 1u) ? (w & 0xFFFFu) : NEG_INF);
                const uint32_t k1 = key(((m >> (c0 + 1)) & 1u) ? (w >> 16) : NEG_INF);
#else
                const uint32_t k0 = key(w & 0xFFFFu), k1 = key(w >> 16);
#endif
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


// grammar fold: the rows' mask words of groups [g0, g1) (one 64 B chunk each, page r of the [32, words] int32 mask)
template <typename AddrGen>
FORCE_INLINE void read_mask_words(const AddrGen& gm, uint32_t scr, uint32_t r, const uint32_t* tile, uint32_t g0,
                                  uint32_t g1) {
    for (uint32_t q = g0; q < g1; ++q) {
        noc_async_read(gm.get_noc_addr(r, (tile[q] * 4) & ~(A - 1)), scr + MK + q * A, A);
    }
}
FORCE_INLINE void mask_words(uint32_t scr, const uint32_t* tile, uint32_t g0, uint32_t g1, uint32_t* mw) {
    for (uint32_t q = g0; q < g1; ++q) {
        mw[q] = *reinterpret_cast<const uint32_t*>(scr + MK + q * A + ((tile[q] * 4) & (A - 1)));
    }
}

// grammar fold: -inf at the 0 bits of row r of a bf16 tile in L1
FORCE_INLINE void mask_tile_row(uint32_t tile_addr, uint32_t r, uint32_t w) {
    uint16_t* lo = reinterpret_cast<uint16_t*>(tile_addr + elem_off(r, 0));
    uint16_t* hi = reinterpret_cast<uint16_t*>(tile_addr + elem_off(r, 16));
    if (w == 0) {
        for (uint32_t c = 0; c < 16; ++c) {
            lo[c] = NEG_INF;
            hi[c] = NEG_INF;
        }
        return;
    }
    uint32_t z = ~w;
    while (z) {
        const uint32_t c = __builtin_ctz(z);
        z &= z - 1;
        (c < 16 ? lo[c] : hi[c - 16]) = NEG_INF;
    }
}
}  // namespace tk
