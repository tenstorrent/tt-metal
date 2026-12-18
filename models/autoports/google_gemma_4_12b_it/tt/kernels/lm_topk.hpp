// SPDX-License-Identifier: Apache-2.0
// LM head per-user top-64 (shared by the writer on BRISC and the compute's pack thread, which scan disjoint users):
// min-heaps of order-preserving integer keys of the fp32 logits; a user's row of a [TH, 32] logits tile is scanned
// only when its row max (the compute's FPU reduce, bf16 precision) can exceed that user's heap minimum.
#pragma once
#include <stdint.h>

namespace lmtopk {
constexpr uint32_t K = 64;

inline uint32_t key_of(uint32_t f) { return (f & 0x80000000u) ? ~f : (f | 0x80000000u); }
inline uint32_t f_of(uint32_t k) { return (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k; }

inline void heap_replace_root(uint32_t* key, uint32_t* id, uint32_t k, uint32_t v) {
    uint32_t i = 0;
    while (true) {
        uint32_t l = 2 * i + 1;
        if (l >= K) {
            break;
        }
        uint32_t r = l + 1;
        uint32_t m = (r < K && key[r] < key[l]) ? r : l;
        if (key[m] >= k) {
            break;
        }
        key[i] = key[m];
        id[i] = id[m];
        i = m;
    }
    key[i] = k;
    id[i] = v;
}

// Users [b0, b1) of one tile: t = the [TH, 32] fp32 tile (face 0 then face 1), mx = its row-max tile (row b at
// [b * 16]), hkey/hid = heaps (user b at [b * K]), vbase = vocab id of the tile's column 0.
template <uint32_t TH>
inline void scan_tile(
    const uint32_t* t, const uint32_t* mx, uint32_t b0, uint32_t b1, uint32_t* hkey, uint32_t* hid, uint32_t vbase) {
    for (uint32_t b = b0; b < b1; ++b) {
        uint32_t* key = hkey + b * K;
        uint32_t* id = hid + b * K;
        uint32_t thr = key[0];
        // row max at bf16 precision (measured; within 1 << 16 of the true max's bits, so within 1 << 16 in key
        // space): skip the row when its key + 2 bf16 ulps <= thr
        const uint32_t km = key_of(mx[b * 16]);
        if (km <= 0xffffffffu - (1u << 17) && km + (1u << 17) <= thr) {
            continue;
        }
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t* row = t + face * TH * 16 + b * 16;
            for (uint32_t c = 0; c < 16; ++c) {
                const uint32_t k = key_of(row[c]);
                if (k > thr) {
                    heap_replace_root(key, id, k, vbase + face * 16 + c);
                    thr = key[0];
                }
            }
        }
    }
}
}  // namespace lmtopk
