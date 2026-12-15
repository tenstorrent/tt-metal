// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// draft_merge: the compute of merge.cpp (the merge of the tp * 16 gathered candidates of every row by the production
// rule + the codebook shard rows) as a plain function over L1 pointers, so that the SAME code is (a) the kernel's and
// (b) compiled for the RISC-V cores and executed by tests/rv32_count.py in tests/test_draft_merge_budget_no_device.py
// (the dynamic instruction count of the real compiler output). See merge.cpp for the tensor contract and the
// -DDM_MUTANT audit mutants.
#pragma once

#include <cstdint>

#ifndef FORCE_INLINE
#define FORCE_INLINE inline __attribute__((always_inline))
#endif
#ifndef DM_MUTANT
#define DM_MUTANT 0
#endif

namespace draft_merge {
constexpr uint32_t topk = 16;

// order-preserving integer key of an fp32 bit pattern (unsigned compare == float compare); -0.0 and +0.0 equal
FORCE_INLINE uint32_t key(uint32_t x) {
    if ((x << 1) == 0) {
        return 0x80000000u;
    }
    return (x & 0x80000000u) ? ~x : (x | 0x80000000u);
}

// candidate (k1, g1) ranks above (k2, g2): value descending, then global id ascending
FORCE_INLINE bool better(uint32_t k1, uint32_t g1, uint32_t k2, uint32_t g2) {
#if DM_MUTANT == 1
    return k1 > k2 || (k1 == k2 && g1 > g2);
#else
    return k1 > k2 || (k1 == k2 && g1 < g2);
#endif
}

// element (r, c < 16) of a 16-bit 32 x 32 tile: faces 0 (rows 0..15) and 2 (rows 16..31), 16 x 16 each
FORCE_INLINE uint32_t tile_off(uint32_t r, uint32_t c) { return ((r >> 4) << 9) + ((r & 15) << 4) + c; }

template <uint32_t n, uint32_t B, uint32_t k, uint32_t tp, uint32_t per>
FORCE_INLINE void compute(
    const volatile uint32_t* inw,
    const volatile uint32_t* ancw,
    uint32_t lo,
    volatile uint32_t* candw,
    volatile uint32_t* pidxw,
    volatile uint32_t* sidxw,
    volatile uint16_t* valsw) {
    constexpr uint32_t in_words = tp * 2 * topk;
    for (uint32_t r = 0; r < n; ++r) {
        uint32_t tk[topk], tg[topk],
            tv[topk];  // the sorted top 16: order key, global id, fp32 value bits (slots >= cnt are not read)
        uint32_t cnt = 0;
        for (uint32_t c = 0; c < tp; ++c) {
            for (uint32_t j = 0; j < topk; ++j) {
                const uint32_t vb = inw[r * in_words + c * 2 * topk + j];
                const uint32_t lid = inw[r * in_words + c * 2 * topk + topk + j];
#if DM_MUTANT == 2
                const uint32_t g = lid;
#else
                const uint32_t g = c * per + lid;
#endif
                const uint32_t kk = key(vb);
                uint32_t pos;
                if (cnt < topk) {
                    pos = cnt++;
                } else if (better(kk, g, tk[topk - 1], tg[topk - 1])) {
                    pos = topk - 1;
                } else {
                    continue;
                }
                while (pos > 0 && better(kk, g, tk[pos - 1], tg[pos - 1])) {
                    tk[pos] = tk[pos - 1];
                    tg[pos] = tg[pos - 1];
                    tv[pos] = tv[pos - 1];
                    --pos;
                }
                tk[pos] = kk;
                tg[pos] = g;
                tv[pos] = vb;
            }
        }
        for (uint32_t s = 0; s < topk; ++s) {
            candw[r * topk + s] = tg[s];
            valsw[tile_off(r, s)] = (uint16_t)(tv[s] >> 16);  // bf16 values are exact in the fp32 high half
        }
    }
    // codebook shard rows: id - chip_base if this chip owns it, the zero row `per` otherwise (unsigned wrap = below
    // chip_base)
    for (uint32_t b = 0; b < B; ++b) {  // (row r = b * k + j: no division by k)
        for (uint32_t j = 0; j < k; ++j) {
            const uint32_t r = b * k + j;
            for (uint32_t s = 0; s < topk; ++s) {
                const uint32_t d = candw[r * topk + s] - lo;
#if DM_MUTANT == 3
                sidxw[r * topk + s] = (d + 1 < per) ? d : per;
#else
                sidxw[r * topk + s] = (d < per) ? d : per;
#endif
                uint32_t pid;
#if DM_MUTANT == 4
                pid = candw[r * topk + s];
#else
                pid = (j == 0) ? ancw[b * topk + s] : candw[(r - 1) * topk + s];
#endif
                const uint32_t e = pid - lo;
                pidxw[r * topk + s] = (e < per) ? e : per;
            }
        }
    }
}
}  // namespace draft_merge
