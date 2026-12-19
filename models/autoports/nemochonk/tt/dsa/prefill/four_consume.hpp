// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace pf::four_consume {
// A full short direct group has four independent rows on each shard.
// Do not touch partial groups, compaction or single-page scans.
static_assert(QUERIES == 4 && SHARDS == 4 && TOKENS == 384 && TOKENS == EPOCH && WORKERS == 96);
constexpr uint32_t ring_id = 54;
constexpr bool active(bool direct_pair, uint32_t count) { return direct_pair && count > 32; }

inline auto ptr(uint32_t address) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); }

constexpr uint32_t ordered_key(uint32_t x) {
    const auto key = x ^ ((0u - (x >> 31)) | 0x80000000u);
    return key + (x == 0x80000000u);
}

// Packed pages group four successive positions from one bank.
// Read pairs before updating either counter. If the two bins coincide,
// both reads saw the initial count so the second write must add two.
template <uint32_t Row, class Words>
inline void page(Words scores, Words keys, Words hist) {
    for (uint32_t lane = 0; lane < 4; ++lane) {
#pragma GCC unroll 4
        for (uint32_t pair = 0; pair < 4; ++pair) {
            const auto src = (pair / 2) * 256 + Row * 16 + (pair % 2) * 8 + lane;
            const auto dst = lane * 8 + 2 * pair;
            const auto x = scores[src], y = scores[src + 4];
            const auto a = ordered_key(x), b = ordered_key(y);
            const auto i = a >> 21, j = b >> 21;
            const auto u = hist[i], v = hist[j];
            keys[dst] = a;
            keys[dst + 1] = b;
            hist[i] = u + 1;
            hist[j] = v + 1 + (i == j);
        }
    }
}

#if defined(TRISC_PACK) || defined(TRISC_UNPACK)
struct Previous {
    uint32_t ring, output, bins;
#ifdef TRISC_PACK
    static constexpr uint32_t row = 3;
#else
    static constexpr uint32_t row = 2;
#endif

    // Sent only after the first LOGITS tile is visible. Both producers
    // have cleared their histograms before this point.
    inline void start() {
        const auto task = ptr(ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
        asm volatile("fence" ::: "memory");
        ring = task[0];
        output = task[1] + row * 32768;
        bins = task[2] + row * 8192;
    }

    inline void run(uint32_t k, uint32_t count) const {
        // The next IK tilization is ordered after packing the previous
        // page. Until both helpers advance, no matmul four pages later
        // can overwrite its slot in the 4 × 4 KiB LOGITS ring.
        const auto prev = k - 32;
        asm volatile("fence" ::: "memory");
        page<row>(ptr(ring + (prev / 32 % 4) * 4096), ptr(output + prev * 4), ptr(bins));
        if (k + 32 >= count) {
            asm volatile("fence" ::: "memory");
            ckernel::mailbox_write(ckernel::ThreadId::BriscThreadId, 1);
        }
    }
};
#endif
}  // namespace pf::four_consume
