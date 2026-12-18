// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace pf::carry {
// Each mover reduces one of four rows. MASK has two private 1 KiB halves,
// free after startup and until the first Q row (after selection and merge).
// A word stores two counts, each capped at TOP before packing.
constexpr uint32_t step = 128, groups = 3;
constexpr uint32_t fine_offset = 32, group_word = fine_offset + groups * 64;
static_assert(SHARDS == 6 && QUERIES == 8 && TOP == 2048 && TOKENS == EPOCH);
static_assert((group_word + 1) * 4 <= 1024);

constexpr uint32_t disjoint(uint32_t total, uint32_t processed) {
    const auto n = sample_keys(total, QUERIES);
    if (!n) {
        return 0;
    }
    // Worker 0 sampled shard 4. The other five workers sampled
    // consecutive pieces of shard 5. Include a shard only if its
    // first sampled key is at or beyond its live scan's exclusive end.
    const auto past4 = boundary(total, 4) + processed;
    const auto past5 = boundary(total, 5) + processed;
    const auto end5 = (total - QUERIES) & ~31u;
    return (past4 + n <= boundary(total, 5) ? 0xffffu : 0u) | (past5 + 5 * n <= end5 ? 0xffff0000u : 0u);
}
static_assert(!disjoint(196607, 8192));
static_assert(!disjoint(196608, 32768));

template <bool Fine>
inline void save(uint32_t dst, uint32_t inbox, uint32_t width) {
    auto count = [&](uint32_t j, uint32_t i) {
        const auto row = words(inbox + j * width);
        return Fine ? uint32_t(reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row)[i]) : row[i];
    };
    const auto columns = width / (Fine ? 2 : 4);
    for (uint32_t i = 0; i < columns; ++i) {
        const auto a = count(0, i);
        const auto b = count(1, i) + count(2, i) + count(3, i) + count(4, i) + count(5, i);
        words(dst)[i] = (a < TOP ? a : TOP) | ((b < TOP ? b : TOP) << 16);
    }
}

template <bool Fine>
inline void restore(uint32_t src, uint32_t inbox, uint32_t valid) {
    // The live list has <=4096 entries, so the sum fits a halfword.
    // The existing quantile pass caps the combined counts by true shard.
    auto row = [&](uint32_t j) {
        auto p = words(inbox + j * step);
        if constexpr (Fine) {
            return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p);
        } else {
            return p;
        }
    };
    for (uint32_t i = 0; i < (Fine ? 64 : 32); ++i) {
        const auto pair = words(src)[i] & valid;
        row(4)[i] = row(4)[i] + (pair & 65535);
        row(5)[i] = row(5)[i] + (pair >> 16);
    }
}

#ifdef LOCAL_PILOT
// The upper halfwords count only true shard five's five sampled
// blocks. Clipping a column at TOP does not change where their
// cumulative sum reaches TOP. Use the low edge of a coarse group if
// its individual columns were not saved during the global pass.
inline uint32_t local_bucket(uint32_t saved) {
    const auto p = words(saved);
    uint32_t take = TOP;
    for (uint32_t group = 32; group-- > 0;) {
        const auto n = p[group] >> 16;
        if (n < take) {
            take -= n;
            continue;
        }
        const auto offset = group - p[group_word];
        if (offset < groups) {
            const auto fine = p + fine_offset + 64 * offset;
            for (uint32_t digit = 64; digit-- > 0;) {
                const auto count = fine[digit] >> 16;
                if (count >= take) {
                    return 64 * group + digit;
                }
                take -= count;
            }
        }
        return 64 * group;
    }
    return 0;
}
#endif
}  // namespace pf::carry
