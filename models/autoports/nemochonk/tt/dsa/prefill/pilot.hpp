// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "cutoff.hpp"
#ifdef NEMO_PILOT_LANES
#include "pilot_lanes.hpp"
#endif

namespace pf {
// A temporary recent-key sample establishes the first global cutoff.
// Each of the six shards reads a different aligned range of keys.
// No ID from this stage is eligible for selection. We subsequently
// score the original causal list, including these pages, in order.
template <uint32_t Half, typename Fetch>
inline void pilot_bound(uint32_t id, uint32_t total, uint32_t nr, uint32_t* threshold, Fetch fetch) {
    const auto n = sample_keys(total, nr);
    if (!n) {
        return;
    }
    constexpr uint32_t cb = Half ? SECOND_LOGITS : LOGITS;
    const auto hist = get_read_ptr(CUTOFF) + Half * 65536;
    const auto base = Half ? get_read_ptr(CUTOFF) + 131072 : get_read_ptr(SORT);
    // The final shard always has at least 32736 keys. Reserving
    // one block from a different true shard keeps replacements
    // available if refinement displaces any of its local winners.
    const auto first = pilot_origin(total, id % SHARDS, n);
    // A pair is sufficient to start either score kernel. Replenish one
    // page after consuming each result. The physical ring wraps exactly.
    auto stage = [&](uint32_t offset) {
#if defined(NEMO_PILOT_BURST) || defined(NEMO_PILOT_TILES)
        fetch(first + offset, false);
        fetch(first + offset, true);
#else
        cb_reserve_back(IK_RM, 4);
        fetch(first + offset, get_write_ptr(IK_RM));
        noc_async_read_barrier();
        cb_push_back(IK_RM, 4);
#endif
    };
#if defined(PILOT_HISTOGRAM) || defined(PILOT_BINS)
    for (uint32_t r = 0; r < 4; ++r) {
#ifdef NEMO_PILOT_LANES
#pragma GCC unroll 16
        for (uint32_t i = 0; i < 2048; ++i) {
            words(hist + r * 8192)[i] = 0;
        }
#else
        clear(hist + r * 8192);
#endif
    }
#endif
    if constexpr (Half) {
        stage(0);
        stage(32);
    }
    for (uint32_t k = 0; k < n; k += 32) {
        cb_wait_front(cb, 1);
#ifdef PILOT_BINS
        // LOGITS is available only after TRISC consumed the key tile,
        // so this slot can be reserved before histogramming its scores.
        if constexpr (Half) {
            if (k + 64 < n) {
#if defined(NEMO_PILOT_BURST) || defined(NEMO_PILOT_TILES)
                fetch(first + k + 64, false);
#else
                cb_reserve_back(IK_RM, 4);
                fetch(first + k + 64, get_write_ptr(IK_RM));
#endif
            }
        }
#endif
        invalidate_l1_cache();
        auto scores = words(get_read_ptr(cb));
#ifdef NEMO_PILOT_LANES
        pilot_lanes::count<Half>(hist, scores);
#else
        for (uint32_t r = 0; r < 4; ++r) {
#if defined(PILOT_HISTOGRAM) || defined(PILOT_BINS)
            const auto row = hist + r * 8192;
            auto even = narrow_counts(row);
            auto odd = narrow_counts(row + FINE_BYTES);
            for (uint32_t f = 0; f < 2; ++f) {
                const auto src = scores + f * 256 + (4 * Half + r) * 16;
#ifdef PILOT_BINS
                const auto bins = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src);
#pragma GCC unroll 4
                for (uint32_t j = 0; j < 16; j += 2) {
                    const auto a = bins[2 * j];
                    const auto b = bins[2 * j + 2];
                    even[a] = even[a] + 1;
                    odd[b] = odd[b] + 1;
                }
#else
#pragma GCC unroll 2
                for (uint32_t j = 0; j < 16; j += 2) {
                    const auto a = cutoff_bin(ordered(src[j]));
                    const auto b = cutoff_bin(ordered(src[j + 1]));
                    even[a] = even[a] + 1;
                    odd[b] = odd[b] + 1;
                }
#endif
            }
#else
            auto dst = words(base + r * 32768) + k;
            // The histogram ignores order. Traverse each face in place.
            for (uint32_t f = 0; f < 2; ++f) {
#pragma GCC unroll 4
                for (uint32_t j = 0; j < 16; ++j) {
                    dst[16 * f + j] = ordered(scores[f * 256 + (4 * Half + r) * 16 + j]);
                }
            }
#endif
        }
#endif
        cb_pop_front(cb, 1);
        if constexpr (Half) {
            if (k + 64 < n) {
#ifdef PILOT_BINS
#if defined(NEMO_PILOT_BURST) || defined(NEMO_PILOT_TILES)
                fetch(first + k + 64, true);
#else
                noc_async_read_barrier();
                cb_push_back(IK_RM, 4);
#endif
#else
                stage(k + 64);
#endif
            }
        }
    }
    uint32_t sizes[4] = {n, n, n, n};
    const auto inbox = get_read_ptr(IDS) + Half * 256;
    global_cutoff<Half, true>(id, 1, hist, base, inbox, sizes);
#ifdef LOCAL_PILOT
    // Use local evidence only while it is disjoint from all future
    // checkpoint counts. Each later quantile includes this shard's
    // clipped pilot counts independently of any removed low scores.
    const bool local = id % SHARDS == SHARDS - 1 && (carry::disjoint(total, FINAL_CUTOFF) >> 16);
#endif
    for (uint32_t r = 0; r < 4; ++r) {
        const auto bound = words(inbox + 32 * r)[0];
        threshold[r] = bound > 8193 ? bound - 8193 : 0;
#ifdef LOCAL_PILOT
        if (local) {
            const auto candidate = words(inbox + 32 * r)[1];
            if (candidate > threshold[r]) {
                threshold[r] = candidate;
            }
        }
#endif
    }
#ifdef KEY_MASKS
    key_filter::send<Half>(total, nr, 0, threshold);
#endif
}
}  // namespace pf
