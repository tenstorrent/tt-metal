// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"
#ifdef HANDOFF_TAIL
#include "handoff.hpp"
#endif
#ifdef REFINE_INDEX
#include "refine.hpp"
#ifdef NEMO_DIRECT_RANK
#include "direct_rank.hpp"
#endif
#ifdef NEMO_FUSED_WINDOW
#include "fused_window.hpp"
#ifdef NEMO_SOURCE_ORDER
#include "source_order.hpp"
#endif
#endif
#endif

namespace pf {
#ifdef NEMO_PAIR_DIGITS
#include "pair_digits.hpp"
#endif
// Scores are immutable until refinement. A crossing edge bucket can
// contain many exponents, so fall back to the full-key selector for
// that case. The interior has exactly 16 bits left after its digit.
#ifdef FAST_TAIL
template <class Offset>
inline bool narrow_merge(uint32_t data, uint32_t result, uint32_t scratch, uint32_t n, uint32_t hist) {
    if (n <= TOP) {
        return false;
    }
    const auto scores = words(data);
    const auto counts = words(hist);
    const int32_t origin = int32_t(scores[n / 2] >> 16) - 1024;
    clear(hist);
    for (uint32_t j = 0; j < n; ++j) {
        const int32_t d = int32_t(scores[j] >> 16) - origin;
        const auto bin = d < 0 ? 0 : d > 2047 ? 2047 : d;
        counts[bin] = counts[bin] + 1;
    }
    uint32_t take = TOP, bin = 2047;
    while (bin && counts[bin] < take) {
        take -= counts[bin--];
    }
    if (bin == 0 || bin == 2047) {
        return false;
    }
    const auto crossing = uint32_t(origin + int32_t(bin));
    const auto lo = crossing << 16;
    auto selected = words(result);
    uint32_t wins = 0;
    if (take == counts[bin]) {
        for (uint32_t i = 0; i < n; ++i) {
            if (scores[i] >= lo) {
                selected[wins++] = i;
            }
        }
        return true;
    }
    auto candidates = reinterpret_cast<volatile tt_l1_ptr Offset*>(scratch);
    uint32_t kept = 0;
    clear(hist, 256);
    for (uint32_t i = 0; i < n; ++i) {
        const auto key = scores[i];
        if (key >= lo) {
            if ((key >> 16) == crossing) {
                candidates[kept++] = i;
                const auto d = (key >> 8) & 255;
                counts[d] = counts[d] + 1;
            } else {
                selected[wins++] = i;
            }
        }
    }
    select<true, false, Offset, true, true, 8>(data, result, scratch, kept, wins, hist, true);
    return true;
}
#endif

inline void count_merge(uint32_t data, uint32_t n, uint32_t hist) {
    clear(hist);
    for (uint32_t i = 0; i < n; ++i) {
        add(hist, words(data)[i]);
    }
}

template <class Offset>
inline void rank_merge(uint32_t data, uint32_t result, uint32_t scratch, uint32_t n, uint32_t hist) {
#ifdef FAST_TAIL
    if (narrow_merge<Offset>(data, result, scratch, n, hist)) {
        return;
    }
#endif
    count_merge(data, n, hist);
    select<true, false, Offset>(data, result, scratch, n, 0, hist, true);
}

// The score lists stay live through release_winners or the fabric
// exchange. In parallel mode each processor has its own 128 KiB scratch.
template <uint32_t Half = 0>
inline void merge_rows(uint32_t id, uint32_t first, uint32_t nr, uint32_t local) {
    constexpr uint32_t page = TOP * 4;
    const auto start = id - id % SHARDS;
    const auto end = first + nr;
    const auto storage = get_read_ptr(SORT);
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(9 + start + j);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
    const auto scores = get_read_ptr(CUTOFF) + Half * 131072;
    const auto ids = scores + page * SHARDS;
    const auto hist = ids + page * SHARDS;
    const auto scratch = hist + 8192;
#ifdef SPLIT_MERGE
    static_assert(LOCAL_ROWS == 2 && (SHARDS == 4 || SHARDS == 6) && ALL_HEADS);
    static_assert(2 * SHARDS * page + 8192 + SHARDS * TOP * 2 <= 131072);
    using Offset = uint16_t;
    constexpr uint32_t limit = Half + 1;
#else
    static_assert((3 * SHARDS + 2) * page + 8192 <= 64 * 4096);
#ifdef REFINE_INDEX
    using Offset = uint32_t;
#endif
    constexpr uint32_t limit = LOCAL_ROWS;
#endif
    for (uint32_t i = Half; i < limit; ++i) {
        const auto r = (id % SHARDS) * LOCAL_ROWS + i;
        if (r >= nr || first + r < TOP) {
            continue;
        }
#ifdef HANDOFF_TAIL
        const auto handoff = handoff_active();
#ifdef NEMO_DIRECT_RANK
        bool joined = false;
        if (handoff && refine::team::active(id, first, nr) &&
            terminal_rank::attempt<Half>(peer, scores, local + page * i, end, r, joined)) {
            continue;
        }
#elif defined(NEMO_FUSED_WINDOW)
        bool joined = false;
        if (handoff && refine::team::active(id, first, nr) &&
            fused_window::attempt<Half>(peer, scores, local + page * i, end, r, joined)) {
            const auto result = local + page * i;
#ifdef NEMO_SOURCE_ORDER
            // A certified combined rank includes the true untrimmed tail.
            // Published lengths remain immutable until release_winners.
            uint32_t extent = 0;
            for (uint32_t j = 0; j < SHARDS; ++j) {
                extent += words(lengths(j))[r];
            }
            if (first + r < 0x7fffffffu && source_order::attempt(result, ids, scores, extent)) {
                continue;
            }
#endif
#ifdef NEMO_PAIR_DIGITS
            if (first + r < 1048576) {
                pair_digits::order(result, ids, scores, hist, first + r);
                continue;
            }
#endif
            for (uint32_t k = 0; k < TOP; ++k) {
                words(result)[k] = words(ids)[words(result)[k]];
            }
            sort_row(result, scores, first + r);
            continue;
        }
#endif
        const auto tail = handoff ? select_tail(peer, scores, ids, end, r) : 0;
        const auto lists = handoff ? SHARDS - 1 : SHARDS;
#else
        constexpr auto lists = SHARDS;
#endif
        uint32_t count = 0;
        for (uint32_t j = 0; j < lists; ++j) {
            const auto lo = boundary(end, j);
            const auto hi = boundary(end, j + 1);
            auto rows = length((hi > first + r + 1 ? first + r + 1 : hi) - lo);
#ifdef TRIM_MERGE
            const auto available = words(lengths(j))[r];
            rows = rows < available ? rows : available;
            if (!rows) {
                continue;
            }
#endif
            const auto src = peer(j, storage + 2 * page * r);
            noc_async_read(src, scores + 4 * count, rows * 4);
            noc_async_read(src + page, ids + 4 * count, rows * 4);
            count += rows;
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
#ifdef HANDOFF_TAIL
        count += tail;
#endif
#ifdef SPLIT_MERGE
        bool ready = false;
#endif
#ifdef REFINE_INDEX
        if (first + r >= 262144) {
            // Keep the lists intact while locating the provisional cutoff.
#ifdef NEMO_RANK_WINDOW
            const auto near = get_read_ptr(Q_RM) + (r % 2) * 8192 + 3072;
            const auto window = refine::rank_window(scores, local + page * i, count, hist, scratch, near);
#else
            constexpr refine::Window window{};
#endif
            if (!window.count) {
                rank_merge<Offset>(scores, local + page * i, scratch, count, hist);
            }
#ifdef SCAN_PROFILE
            const auto refine_start = stamp();
#endif
#ifdef NEMO_TEAM_REFINE
#if defined(NEMO_FUSED_WINDOW) || defined(NEMO_DIRECT_RANK)
            // A failed speculative repair already joined the other four
            // processors. Rebuild from immutable inputs and rescore locally.
            const bool parallel = !joined && refine::team::active(id, first, nr);
#else
            const bool parallel = refine::team::active(id, first, nr);
#endif
#else
            constexpr bool parallel = false;
#endif
            const bool repaired = refine::cutoff<Half>(r, scores, ids, count, local + page * i, parallel, window);
#ifdef SCAN_PROFILE
            words(get_read_ptr(INFO) + 1024)[6 + Half] = stamp() - refine_start;
#endif
#ifdef SPLIT_MERGE
            ready = repaired;
#else
            (void)repaired;
#endif
        }
#endif
#ifdef SPLIT_MERGE
        const auto result = local + page * i;
        if (!ready) {
            rank_merge<Offset>(scores, result, scratch, count, hist);
        }
#ifdef NEMO_TAIL_ORDER
        if (handoff && first + r < 0x7fffffffu) {
            // The first five lists each span at least TOP causal
            // positions, so count - tail is the prefix in select_tail.
            // With a longer tail the map covers exactly count inputs.
            const auto raw = words(lengths(SHARDS - 1))[r];
            if (raw <= TOP ? source_order::attempt(result, ids, scores, count)
                           : source_order::attempt<true>(result, ids, scores, count - tail + raw)) {
                continue;
            }
        }
#endif
#ifdef NEMO_SOURCE_ORDER
        // With a short tail the regular rank also sees the original
        // sequence before any terminal reordering on the last shard.
        if (handoff && words(lengths(SHARDS - 1))[r] <= TOP && first + r < 0x7fffffffu &&
            source_order::attempt(result, ids, scores, count)) {
            continue;
        }
#endif
#ifdef NEMO_PAIR_DIGITS
        if (first + r >= 131072 && first + r < 1048576) {
            // The candidate scores have expired. The original IDs stay
            // live, and the 8 KiB histogram above them is private.
            pair_digits::order(result, ids, scores, hist, first + r);
            continue;
        }
#endif
        for (uint32_t k = 0; k < TOP; ++k) {
            words(result)[k] = words(ids)[words(result)[k]];
        }
#ifdef ORDERED_BITS
        // Both data movers own 128 KiB each until they release the IDs.
        sort_row(result, scores, first + r);
#endif
#else
        count_merge(scores, count, hist);
        select(scores, local + page * i, scratch, count, 0, hist, true, ids);
#endif
    }
}

}  // namespace pf
