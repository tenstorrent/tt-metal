// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk — local L1 byte mover shared by the row-split and tile-shift writers.
//
// Used only where the NoC cannot move the bytes directly: a source run whose L1 offset is
// not 16-byte aligned (row-split) or an element shift inside a tile (tile-shift). Bit-exact.
//   l1_copy:         exact byte count; word copy when dst/src/n allow, word funnel shift when
//                    only src is misaligned, else half-word / byte copy.
//   l1_copy_round4:  dst word-aligned; writes n rounded up to 4 bytes (the caller owns the
//                    tail bytes) so a misaligned source still moves as aligned words.
// Funnel shift: reads at most one aligned word past the source run (still L1).

#pragma once

#include <cstdint>

namespace g6_chunk {

// Orders the plain (non-volatile) L1 stores of a copy before the NoC command that reads them.
inline void copy_fence() { asm volatile("" ::: "memory"); }

// dst word-aligned; copies n_words words from byte address src (any alignment). Plain pointers
// and a 4-wide unroll let the in-order core keep several L1 loads in flight.
inline void l1_copy_words(uint32_t dst, uint32_t src, uint32_t n_words) {
    auto* d = reinterpret_cast<uint32_t*>(dst);
    const uint32_t sh = src & 3u;
    const auto* s = reinterpret_cast<const uint32_t*>(src - sh);
    uint32_t i = 0;
    if (sh == 0) {
        for (; i + 4 <= n_words; i += 4) {
            const uint32_t a = s[i], b = s[i + 1], c = s[i + 2], e = s[i + 3];
            d[i] = a;
            d[i + 1] = b;
            d[i + 2] = c;
            d[i + 3] = e;
        }
        for (; i < n_words; ++i) {
            d[i] = s[i];
        }
        copy_fence();
        return;
    }
    const uint32_t rs = sh << 3;
    const uint32_t ls = 32 - rs;
    uint32_t w0 = s[0];
    for (; i + 4 <= n_words; i += 4) {
        const uint32_t a = s[i + 1], b = s[i + 2], c = s[i + 3], e = s[i + 4];
        d[i] = (w0 >> rs) | (a << ls);
        d[i + 1] = (a >> rs) | (b << ls);
        d[i + 2] = (b >> rs) | (c << ls);
        d[i + 3] = (c >> rs) | (e << ls);
        w0 = e;
    }
    for (; i < n_words; ++i) {
        const uint32_t w1 = s[i + 1];
        d[i] = (w0 >> rs) | (w1 << ls);
        w0 = w1;
    }
    copy_fence();
}

inline void l1_copy_round4(uint32_t dst, uint32_t src, uint32_t n_bytes) {
    l1_copy_words(dst, src, (n_bytes + 3) >> 2);
}

inline void l1_copy(uint32_t dst, uint32_t src, uint32_t n_bytes) {
    if (((dst | n_bytes) & 3u) == 0) {
        l1_copy_words(dst, src, n_bytes >> 2);
    } else if (((dst | src | n_bytes) & 1u) == 0) {
        auto* d = reinterpret_cast<volatile uint16_t*>(dst);
        auto* s = reinterpret_cast<volatile uint16_t*>(src);
        for (uint32_t i = 0; i < (n_bytes >> 1); ++i) {
            d[i] = s[i];
        }
    } else {
        auto* d = reinterpret_cast<volatile uint8_t*>(dst);
        auto* s = reinterpret_cast<volatile uint8_t*>(src);
        for (uint32_t i = 0; i < n_bytes; ++i) {
            d[i] = s[i];
        }
    }
}

}  // namespace g6_chunk
