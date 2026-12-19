// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace pf::quarters {
constexpr uint32_t bins = 2048, take = 2048;

struct Cut {
    uint32_t digit, wins, ties;
    bool exact;
};

// The four chronological runs use disjoint output intervals. Their first
// offsets are the exclusive prefix sums, including the entire cutoff bin
// among winners only when it fills the remaining quota exactly.
template <class Words>
inline Cut divide(Words counts, uint32_t (&winner)[4], uint32_t (&tie)[4]) {
    uint32_t a = 0, b = 0, c = 0, d = 0;
    for (uint32_t digit = bins - 1;; --digit) {
        const auto w = counts[digit], x = counts[bins + digit], y = counts[2 * bins + digit],
                   z = counts[3 * bins + digit];
        const auto wins = a + b + c + d;
        const auto ties = w + x + y + z;
        if (wins + ties >= take) {
            const bool exact = wins + ties == take;
            tie[0] = winner[0] = 0;
            tie[1] = w;
            tie[2] = w + x;
            tie[3] = w + x + y;
            winner[1] = a + (exact ? tie[1] : 0);
            winner[2] = a + b + (exact ? tie[2] : 0);
            winner[3] = a + b + c + (exact ? tie[3] : 0);
            return {digit, wins, ties, exact};
        }
        a += w;
        b += x;
        c += y;
        d += z;
    }
}

template <class Words, class Shorts>
inline void scatter(
    Words keys,
    Words picked,
    Shorts ties,
    Words hist,
    uint32_t first,
    uint32_t last,
    uint32_t winner,
    uint32_t tie,
    uint32_t digit,
    bool exact) {
    if (!exact) {
        for (uint32_t j = 0; j < 256; ++j) {
            hist[j] = 0;
        }
    }
    const auto lo = digit << 21;
    auto emit = [&](uint32_t key, uint32_t index) {
        if (key >= lo) {
            if (!exact && key >> 21 == digit) {
                const auto d = (key >> 13) & 255;
                ties[tie++] = static_cast<uint16_t>(index);
                hist[d] = hist[d] + 1;
            } else {
                picked[winner++] = index;
            }
        }
    };
    auto k = first;
    for (; k + 4 <= last; k += 4) {
        const auto a = keys[k], b = keys[k + 1], c = keys[k + 2], d = keys[k + 3];
        emit(a, k);
        emit(b, k + 1);
        emit(c, k + 2);
        emit(d, k + 3);
    }
    for (; k < last; ++k) {
        emit(keys[k], k);
    }
}
#ifdef NEMO_ZERO_SCATTER
// Both signed zero encodings become 0x80000000 in ordered(). Its
// high eleven bits also include small positive values, so verify the
// low bits of every member, including those beyond the tie quota.
constexpr uint32_t zero_digit = 1024;
template <class Words>
inline uint32_t scatter_zero(Words keys, Words picked, uint32_t first, uint32_t last, uint32_t winner, uint32_t tie) {
    uint32_t seen = 0;
    auto emit = [&](uint32_t key, uint32_t index) {
        if (key >= 0x80000000u) {
            if (key >> 21 == zero_digit) {
                seen |= key;
                if (tie < take) {
                    picked[tie++] = index;
                }
            } else {
                picked[winner++] = index;
            }
        }
    };
    uint32_t k = first;
    for (; k + 4 <= last; k += 4) {
        const auto a = keys[k], b = keys[k + 1], c = keys[k + 2], d = keys[k + 3];
        emit(a, k);
        emit(b, k + 1);
        emit(c, k + 2);
        emit(d, k + 3);
    }
    for (; k < last; ++k) {
        emit(keys[k], k);
    }
    return seen & 0x1fffffu;
}
#endif
#ifdef NEMO_FOUR_SCATTER
inline auto ptr(uint32_t address) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address); }

// All four old histograms are dead. Keep the new 256-bin histograms in
// their first KiB and the immutable work descriptions in their second.
inline uint32_t descriptor(uint32_t counts, uint32_t j) { return counts + 8192 * j + 1024; }
inline void run(uint32_t task) {
    const auto p = ptr(task);
#ifdef NEMO_ZERO_SCATTER
    if (p[7] == zero_digit && !p[8]) {
        // A separate result word follows the immutable descriptor.
        p[10] = scatter_zero(ptr(p[0]), ptr(p[1]), p[3], p[4], p[5], p[9] + p[6]);
        asm volatile("fence" ::: "memory");
        return;
    }
#endif
    auto ties = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(p[2]);
    scatter(ptr(p[0]), ptr(p[1]), ties, ptr(task - 1024), p[3], p[4], p[5], p[6], p[7], p[8]);
}
#endif
}  // namespace pf::quarters
