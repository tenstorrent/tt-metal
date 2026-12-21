// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fused draft step (DSV41_DRAFTF_CHAIN): the scan of the biased logits shared by the writer (first half of a core's
// column tiles) and the reader (second half), and the merges of the reduction. A candidate is one word,
// key16(bf16) << 16 | 0xFFFF - index, so one unsigned compare orders by bf16 value, then by the lower index; every real
// candidate is > 0 (indices < 0xFFFF), 0 marks an empty entry. A block (one core / group) is, per user, 32 candidates
// sorted descending, then per user (max bits, index) of the exact fp32 argmax.
#pragma once
#include <stdint.h>
#include <ttnn/operations/reduction/argmax/device/kernels/argmax_common.hpp>

namespace fstep {

inline uint32_t key16(uint32_t b) { return (b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u); }
inline uint32_t unkey16(uint32_t k) { return (k & 0x8000u) ? (k & 0x7FFFu) : ((~k) & 0xFFFFu); }

inline void sift_down(uint32_t* h, uint32_t i) {
    const uint32_t x = h[i];
    while (true) {
        uint32_t c = 2 * i + 1;
        if (c >= 32) {
            break;
        }
        if (c + 1 < 32 && h[c + 1] < h[c]) {
            ++c;
        }
        if (h[c] >= x) {
            break;
        }
        h[i] = h[c];
        i = c;
    }
    h[i] = x;
}

inline void sort_desc(uint32_t* a) {
    for (uint32_t i = 1; i < 32; ++i) {
        const uint32_t x = a[i];
        uint32_t j = i;
        while (j > 0 && a[j - 1] < x) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = x;
    }
}

// FS_SORTASC (DSV41_RFL_FSTEP_SORTASC): the min-heap array is close to ascending, so an ascending insertion sort moves
// far fewer words; the block is then copied out reversed. The keys are distinct (and the empty word 0 is one value),
// so the descending list is the same either way.
inline void sort_asc(uint32_t* a) {
    for (uint32_t i = 1; i < 32; ++i) {
        const uint32_t x = a[i];
        uint32_t j = i;
        while (j > 0 && a[j - 1] > x) {
            a[j] = a[j - 1];
            --j;
        }
        a[j] = x;
    }
}

template <uint32_t U>
struct Scan {
    uint32_t max_val[U], max_idx[U], cnt[U];
    uint32_t heap[U][32];  // (local memory: the inner loop)
    void init() {
        for (uint32_t u = 0; u < U; ++u) {
            max_val[u] = NEG_INF_FLOAT32;
            max_idx[u] = 0;
            cnt[u] = 0;
        }
    }
    // one fp32 tile of biased logits (rows u < U valid), columns col0 .. col0 + 31; DBG bit 1: argmax only
    template <uint32_t DBG>
    void tile(volatile tt_l1_ptr uint32_t* v, uint32_t col0) {
        for (uint32_t u = 0; u < U; ++u) {
            uint32_t* hp = heap[u];
            uint32_t mv = max_val[u], mi = max_idx[u], n = cnt[u];
            for (uint32_t h = 0; h < 2; ++h) {
                volatile tt_l1_ptr uint32_t* row = v + h * 256 + u * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t x = row[j];
                    const uint32_t id = col0 + h * 16 + j;
                    if (argmax_float32_greater(x, mv)) {
                        mv = x;
                        mi = id;
                    }
                    if constexpr ((DBG & 2) == 0) {
                        const uint32_t b16 = (x + 0x7FFFu + ((x >> 16) & 1u)) >> 16;
                        const uint32_t e = (key16(b16) << 16) | (0xFFFFu - id);
                        if (n < 32) {
                            hp[n++] = e;
                            if (n == 32) {
                                for (int32_t i = 15; i >= 0; --i) {
                                    sift_down(hp, (uint32_t)i);
                                }
                            }
                        } else if (e > hp[0]) {
                            hp[0] = e;
                            sift_down(hp, 0);
                        }
                    }
                }
            }
            max_val[u] = mv;
            max_idx[u] = mi;
            cnt[u] = n;
        }
    }
    // sorted block into out (L1)
    void finish(uint32_t* out) {
        for (uint32_t u = 0; u < U; ++u) {
            uint32_t* hp = heap[u];
            for (uint32_t i = cnt[u]; i < 32; ++i) {
                hp[i] = 0;
            }
#ifdef FS_SORTASC
            sort_asc(hp);
            for (uint32_t i = 0; i < 32; ++i) {
                out[u * 32 + i] = hp[31 - i];
            }
#else
            sort_desc(hp);
            for (uint32_t i = 0; i < 32; ++i) {
                out[u * 32 + i] = hp[i];
            }
#endif
            out[U * 32 + 2 * u] = max_val[u];
            out[U * 32 + 2 * u + 1] = max_idx[u];
        }
    }
};

// merge n blocks (in core / column order) into out: per user the best 32 of the sorted lists; argmax: the first maximum
template <uint32_t U>
inline void merge_blocks(const uint32_t* const* src, uint32_t n, uint32_t* out) {
    for (uint32_t u = 0; u < U; ++u) {
        uint32_t hd[32];
        uint32_t hv[32];
        for (uint32_t k = 0; k < n; ++k) {
            hd[k] = 0;
            hv[k] = src[k][u * 32];
        }
        for (uint32_t o = 0; o < 32; ++o) {
            uint32_t b = 0;
            uint32_t bv = hv[0];
            for (uint32_t k = 1; k < n; ++k) {
                if (hv[k] > bv) {
                    b = k;
                    bv = hv[k];
                }
            }
            out[u * 32 + o] = bv;
            const uint32_t nh = ++hd[b];
            hv[b] = nh < 32 ? src[b][u * 32 + nh] : 0u;
        }
        uint32_t mv = NEG_INF_FLOAT32, mi = 0;
        for (uint32_t k = 0; k < n; ++k) {
            const uint32_t pv = src[k][U * 32 + 2 * u];
            if (argmax_float32_greater(pv, mv)) {
                mv = pv;
                mi = src[k][U * 32 + 2 * u + 1];
            }
        }
        out[U * 32 + 2 * u] = mv;
        out[U * 32 + 2 * u + 1] = mi;
    }
}

}  // namespace fstep
