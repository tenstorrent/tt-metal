// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "io.hpp"
#ifdef KEY_MASKS
#include "key_mask_io.hpp"
#endif
#include "ckernel.h"
#include "ckernel_defs.h"
#ifdef PAIRED_COUNTS
#include "paired_counts.hpp"
#endif

namespace pf {
constexpr bool profile = get_compile_time_arg_val(6) != 0;
inline uint32_t stamp() {
    if constexpr (profile) {
        return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    return 0;
}
#ifdef NEMO_IDLE_BINS
struct BinProgress {
    uint32_t checkpoint = 0;
    uint32_t turn = 0;
    uint32_t cursor[4] = {};
};
#endif
struct Counters {
#ifdef NEMO_IDLE_BINS
    BinProgress bins;
#endif
    uint32_t entry = 0;
    uint32_t index = 0;
    uint32_t gather = 0;
    uint32_t selection = 0;
    uint32_t attention = 0;
};
inline uint32_t ordered(uint32_t bits) {
    if ((bits << 1) == 0) {
        bits = 0;
    }
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

// Rank by the top eleven bits of the monotonic IEEE key, then refine
// only the cutoff bin in eight-bit passes. No approximation of scores.
inline uint32_t coarse(uint32_t key) { return key >> 21; }

inline void clear(uint32_t hist, uint32_t n = 2048) {
    for (uint32_t d = 0; d < n; ++d) {
        words(hist)[d] = 0;
    }
}

#ifdef CANONICAL_ORDER
// Stable low and high digit passes over the final winners. Both scratch
// regions are private to this worker and unused once ranking is complete.
template <bool High>
inline void digit_pass(uint32_t src, uint32_t dst, uint32_t histogram, uint32_t last) {
    auto counts = words(histogram);
    const uint32_t bins = High ? (last >> 10) + 1 : 1024;
    const auto digit = [](uint32_t v) { return High ? v >> 10 : v & 1023u; };
    clear(histogram, bins);
    auto in = words(src);
    auto out = words(dst);
    for (uint32_t j = 0; j < TOP; ++j) {
        auto d = digit(in[j]);
        counts[d] = counts[d] + 1;
    }
    uint32_t start = 0;
    for (uint32_t i = 0; i < bins; ++i) {
        const auto count = counts[i];
        counts[i] = start;
        start += count;
    }
    for (uint32_t j = 0; j < TOP; ++j) {
        const auto pos = in[j];
        const auto d = digit(pos);
        const auto ix = counts[d];
        counts[d] = ix + 1;
        out[ix] = pos;
    }
}

inline void sort_row(uint32_t ids, uint32_t scratch, uint32_t last) {
#ifdef EARLY_NATIVE
    if (last < 32768) {
        return;
    }
#endif
#ifdef ORDERED_BITS
    if (last < 131072) {
        // A winner appears once. Mark its bit, then enumerate set bits
        // from low to high without sorting or changing the winner set.
        auto chosen = words(ids);
        auto bits = words(scratch);
        const uint32_t n = last / 32 + 1;
        clear(scratch, n);
        uint32_t repeated = 0;
        for (uint32_t k = 0; k < TOP; ++k) {
            const auto index = chosen[k];
            const auto present = bits[index / 32];
            const auto bit = 1u << (index % 32);
            repeated |= present & bit;
            bits[index / 32] = present | bit;
        }
        // Multiplying an isolated bit by a de Bruijn constant gives
        // a distinct five-bit address for each of its 32 positions.
        constexpr uint8_t offset[32] = {0,  1,  28, 2,  29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4,  8,
                                        31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6,  11, 5,  10, 9};
        if (!repeated) {
            uint32_t output = 0;
            for (uint32_t j = 0; j < n; ++j) {
                for (auto mask = bits[j]; mask; mask &= mask - 1) {
                    const uint32_t slot = ((mask & -mask) * 0x077cb531u) >> 27;
                    chosen[output++] = 32 * j + offset[slot];
                }
            }
            return;
        }
    }
#endif
    const auto hist = scratch + TOP * 4;
    digit_pass<false>(ids, scratch, hist, last);
    digit_pass<true>(scratch, ids, hist, last);
}

inline void chronological(uint32_t id, uint32_t first, uint32_t owned, uint32_t local) {
    const auto scratch = get_write_ptr(CUTOFF);
    for (uint32_t i = 0; i < LOCAL_ROWS; ++i) {
        const auto r = (id % SHARDS) * LOCAL_ROWS + i;
        if (r < owned && first + r >= TOP) {
            const auto ids = local + i * TOP * 4;
            sort_row(ids, scratch, first + r);
        }
    }
}
#endif

inline void add(uint32_t hist, uint32_t key) {
    auto p = words(hist);
    const auto d = coarse(key);
    p[d] = p[d] + 1;
}

// The row-major cache is read in bank order on complete pages.
// Pre-tiled pages are already chronological, even on a partial page.
constexpr uint32_t score_column(uint32_t j, bool packed = true) {
#ifdef TILED_INDEX_CACHE
    return j;
#else
    return packed ? (j % 8) * 4 + j / 8 : j;
#endif
}
constexpr uint32_t score_offset(uint32_t r, uint32_t j) {
    const auto col = score_column(j);
    return (col / 16) * 256 + r * 16 + col % 16;
}

#ifdef INTERLEAVE_ROWS
inline uint32_t direct_key(uint32_t bits) {
    const auto key = bits ^ ((0u - (bits >> 31)) | 0x80000000u);
    return key + (bits == 0x80000000u);
}

// The two histograms are disjoint even when both rows have the same
// score. Issue the independent increments together, preserving bank
// order within each row so consecutive equal digits still accumulate.
template <uint32_t Odd>
inline void add_row_pair(
    volatile tt_l1_ptr uint32_t* scores, uint32_t first, uint32_t second, uint32_t histogram, uint32_t size) {
    static_assert(PACKED_KEYS);
    auto out0 = words(first) + size;
    auto out1 = words(second) + size;
    auto h0 = words(histogram + Odd * 8192);
    auto h1 = h0 + 4096;
    for (uint32_t row = 0; row < 4; ++row, ++scores) {
#pragma GCC unroll 8
        for (uint32_t bank = 0; bank < 8; ++bank) {
            const auto j = row * 8 + bank;
            const auto at = Odd * 16 + (bank / 4) * 256 + (bank % 4) * 4;
#ifdef SFPU_KEYS
            constexpr uint32_t a = PITCH * 16, b = 2 * a;
            const auto x0 = scores[at + a], x1 = scores[at + a + 32];
            const auto y0 = scores[at + b], y1 = scores[at + b + 32];
            const auto key0 = x0 ^ y0, key1 = x1 ^ y1;
#else
            const auto a = scores[at], b = scores[at + 32];
            const auto key0 = direct_key(a), key1 = direct_key(b);
#endif
            auto counter0 = h0 + coarse(key0), counter1 = h1 + coarse(key1);
            const auto x = counter0[0], y = counter1[0];
            out0[j] = key0;
            out1[j] = key1;
            counter0[0] = x + 1;
            counter1[0] = y + 1;
        }
    }
}
#endif

inline void add_scores(
    uint32_t r,
    uint32_t first,
    uint32_t k,
    uint32_t end,
    volatile tt_l1_ptr uint32_t* scores,
    uint32_t output,
    uint32_t hist,
    uint32_t& size) {
    const auto limit = first + r + 1;
    const auto n = k >= limit ? 0 : (k + 32 <= limit ? 32 : limit - k);
    auto dest = words(output + size * 4);
    const auto counts = hist + 8192 * r;
    if (PACKED_KEYS && n == 32) {
        for (uint32_t row = 0; row < 4; ++row) {
            // Read the four chronological groups of eight banks.
#pragma GCC unroll 8
            for (uint32_t bank = 0; bank < 8; ++bank) {
                const auto x = score_offset(r, row * 8 + bank);
                const auto key = ordered(scores[x]);
                add(counts, key);
                dest[row * 8 + bank] = key;
            }
        }
    } else {
        for (uint32_t j = 0; j < n; ++j) {
            const auto c = score_column(j, PACKED_KEYS && k + 32 <= end);
            const auto key = ordered(scores[(c / 16) * 256 + r * 16 + c % 16]);
            add(counts, key);
            dest[j] = key;
        }
    }
    size += n;
}

#ifdef REPEAT_EXIT
// Large exact ties arise when all four index heads are inactive.
// A match on the current radix digit alone never proves equality.
template <typename Offset>
inline bool same_keys(volatile tt_l1_ptr uint32_t* scores, volatile tt_l1_ptr Offset* candidates, uint32_t n) {
    const auto key = scores[candidates[0]];
    if (scores[candidates[n - 1]] != key) {
        return false;
    }
    uint32_t i = 1;
    for (; i + 4 < n; i += 4) {
        const auto a = candidates[i], b = candidates[i + 1], c = candidates[i + 2], d = candidates[i + 3];
        const auto diff = (scores[a] ^ key) | (scores[b] ^ key) | (scores[c] ^ key) | (scores[d] ^ key);
        if (diff) {
            return false;
        }
    }
    for (; i + 1 < n; ++i) {
        if (scores[candidates[i]] != key) {
            return false;
        }
    }
    return true;
}
#endif

// Only previous winners have an explicit position. New keys are contiguous in
// absolute token order. Cutoff candidates stay in input order throughout every
// pass so ties at the final bit resolve by earliest position across stripes.
template <
    bool Direct = false,
    bool Stream = false,
    class Offset = uint32_t,
    bool Resume = false,
    bool Precount = false,
    int FirstShift = 13>
inline void select(
    uint32_t buf,
    uint32_t ids,
    uint32_t scratch,
    uint32_t n,
    uint32_t base,
    uint32_t counts,
    bool last,
    uint32_t lookup = 0) {
    const auto scores = words(buf);
    auto out = words(ids);
    if (!Resume && n <= TOP) {
        // An earlier row can end in the previous stripe while a later row
        // crosses the boundary. Preserve its already selected positions.
        if (base) {
            return;
        }
        for (uint32_t j = 0; j < n; ++j) {
            out[j] = lookup ? words(lookup)[j] : j;
        }
        return;
    }
    auto hist = words(counts);
    auto selected = Direct ? out : words(scratch);
    auto other = words(scratch + TOP * 4);
    // Streaming compaction has explicit positions, so its scratch space
    // for candidate keys can start directly after the selected IDs.
    constexpr uint32_t temp = Stream ? TOP * 4 : TOP * 8;
    auto candidates = reinterpret_cast<volatile tt_l1_ptr Offset*>(Direct ? scratch : scratch + temp);
    // A parallel first pass already populated the result prefix
    // and stable crossing-digit list. Base carries the winner count.
    static_assert(!Resume || Direct);
    static_assert(!Precount || Resume);
    uint32_t wins = Resume ? base : 0;
    int shift = Resume ? FirstShift : 32;
    while (true) {
#ifdef REPEAT_EXIT
        // Every remaining digit would preserve this candidate order.
        // Earlier winners stay in place, including a split first pass.
        if (shift != 32 && n >= 512 && same_keys(scores, candidates, n)) {
            for (uint32_t j = 0; j < TOP - wins; ++j) {
                selected[wins + j] = candidates[j];
            }
            break;
        }
#endif
        if (shift != 32 && !(Precount && shift == FirstShift)) {
            clear(counts, 256);
            for (uint32_t j = 0; j < n; ++j) {
                const auto d = (scores[candidates[j]] >> shift) & 255;
                hist[d] = hist[d] + 1;
            }
        }
        uint32_t take = TOP - wins, bin = shift == 32 ? 2047 : 255;
        while (bin && hist[bin] < take) {
            take -= hist[bin];
            --bin;
        }
        const bool stop = shift == 0 || hist[bin] == take;
        uint32_t keep = 0;
        const auto lo = bin << 21;
        if (shift == 32 && !stop) {
            // The first pass is over the entire stripe.
            for (uint32_t j = 0; j < n; ++j) {
                const auto key = scores[j];
                if (key >= lo) {
                    if (coarse(key) == bin) {
                        candidates[keep++] = j;
                    } else {
                        selected[wins++] = j;
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < n; ++j) {
                const auto ix = shift == 32 ? j : candidates[j];
                const auto key = scores[ix];
                const auto d = shift == 32 ? coarse(key) : (key >> shift) & 255;
                if (d > bin || (stop && d == bin && take > 0)) {
                    take -= (d == bin);
                    selected[wins++] = ix;
                } else if (d == bin) {
                    candidates[keep++] = ix;
                }
            }
        }
        if (stop) {
            break;
        }
        shift = shift == 32 ? 13 : (shift < 8 ? 0 : shift - 8);
        n = keep;
    }
    if constexpr (Direct) {
        return;
    }
    if (base > 0) {
        for (uint32_t i = 0; i < TOP; ++i) {
            const auto ix = selected[i];
            other[i] = ix < TOP ? out[ix] : base + ix - TOP;
        }
    }
    if (!last) {
        auto keys = words(scratch + temp);
        for (uint32_t i = 0; i < TOP; ++i) {
            keys[i] = scores[selected[i]];
        }
        for (uint32_t i = 0; i < TOP; ++i) {
            scores[i] = keys[i];
        }
    }
    auto source = base > 0 ? other : selected;
    for (uint32_t i = 0; i < TOP; ++i) {
        out[i] = lookup ? words(lookup)[source[i]] : source[i];
    }
}

#if defined(SPLIT_DIRECT) && !defined(SHORT_DIRECT)
// The two direct rows have at most 32768 scores apiece. Their
// candidate positions fit in uint16_t, leaving room for both passes.
inline uint32_t histogram_base(uint32_t local) {
#ifdef EARLY_DIRECT
    // The eight-query layout has only two ID slots. The input IK
    // aliases are drained by both peers before these writes start.
    return get_read_ptr(DATA);
#else
    return local + 2 * TOP * 4;
#endif
}
template <uint32_t Half>
inline void select_direct(uint32_t id, uint32_t first, uint32_t count, uint32_t local, uint32_t hist, uint32_t data) {
    static_assert(ALL_HEADS && LOCAL_ROWS == 2 && TOKENS == EPOCH);
#ifdef THIRD_DIRECT
    if (direct_rank(id) == 2) {
        return;
    }
#endif
    const auto row = (id % 2) * 2 + Half;
    if (row >= count) {
        return;
    }
    const auto counts = histogram_base(local) + Half * TOP * 4;
    const auto keys = Half ? hist + 128 * 1024 : data;
    select<true, false, uint16_t>(keys, local + Half * TOP * 4, hist + Half * 65536, first + row + 1, 0, counts, true);
}
#endif

#ifdef COMPACT_INDEX
#ifdef ADAPTIVE_COMPACT
// A full intermediate list can have nearly all keys in one coarse
// bucket. Determine the exact cutoff with two histograms, then emit
// winners once. Reproduce select()'s order even among distinct scores:
// refinement can later turn two different scores into a tie.
inline void adaptive_compact(
    uint32_t scores,
    uint32_t positions,
    uint32_t hist,
    uint32_t scratch,
    uint32_t n,
    uint32_t high,
    uint32_t above,
    uint32_t& threshold,
    uint32_t destination) {
    auto counts = words(hist);
    auto keys = words(scores);
    auto ids = words(positions);
    auto tmp = words(scratch);
    const bool single = counts[high] == n;
    const auto first = keys[0];
    uint32_t different = 0, m = 0;
    clear(hist);
    for (uint32_t i = 0; i < n; ++i) {
        const auto key = keys[i];
        if (coarse(key) == high) {
            const auto d = (key >> 10) & 2047;
            counts[d] = counts[d] + 1;
            tmp[m++] = key;
            different |= key ^ first;
        }
    }
    if (single && !different) {
        // An intermediate list already has the first TOP positions.
        if (destination != positions) {
            noc_async_read(get_noc_addr(positions), destination, TOP * 4);
            noc_async_read_barrier();
        }
        threshold = first;
        return;
    }

    // The original pass after the high eleven bits consumes eight
    // bits. Its terminal case retains the whole crossing bucket in
    // input order, interleaved with every higher digit in this pass.
    uint32_t mid = 2047, ahead = above;
    while (ahead + counts[mid] < TOP) {
        ahead += counts[mid--];
    }
    uint32_t before_mid = ahead, through_mid = ahead;
    for (uint32_t i = mid + 1; i <= (mid | 7); ++i) {
        before_mid -= counts[i];
    }
    for (uint32_t i = mid & ~7u; i <= mid; ++i) {
        through_mid += counts[i];
    }

    clear(hist, 1024);
    for (uint32_t i = 0; i < m; ++i) {
        const auto key = tmp[i];
        if (((key >> 10) & 2047) == mid) {
            const auto d = key & 1023;
            counts[d] = counts[d] + 1;
        }
    }
    uint32_t low = 1023;
    while (ahead + counts[low] < TOP) {
        ahead += counts[low--];
    }
    // The next original eight-bit digit ends at bit five.
    uint32_t before_low = ahead, through_low = ahead;
    for (uint32_t i = low + 1; i <= (low | 31); ++i) {
        before_low -= counts[i];
    }
    for (uint32_t i = low & ~31u; i <= low; ++i) {
        through_low += counts[i];
    }

    const auto cutoff = (high << 21) | (mid << 10) | low;
    const auto first_limit = cutoff | 0x1fffff;
    const auto second_limit = through_mid == TOP ? 0u : cutoff | 8191;
    const auto third_limit = through_low == TOP ? 0u : cutoff | 31;
    uint32_t quota = TOP - ahead, head = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const auto key = keys[i];
        if (key < cutoff || (key == cutoff && !quota)) {
            continue;
        }
        quota -= key == cutoff;
        const auto slot = key > first_limit    ? head++
                          : key > second_limit ? above++
                          : key > third_limit  ? before_mid++
                                               : before_low++;
        tmp[slot] = key;
        tmp[TOP + slot] = ids[i];
    }
    noc_async_read(get_noc_addr(scratch), scores, TOP * 4);
    noc_async_read(get_noc_addr(scratch + TOP * 4), destination, TOP * 4);
    noc_async_read_barrier();
    threshold = cutoff;
}
#endif

// Only the final pass needs an exact top-k set. In earlier passes keep
// every candidate at or above the crossing bucket, preserving order.
// If a bucket is too large (including an all-tie row), fall back to the
// exact selector and its chronological tie resolution.
inline bool compact(
    uint32_t scores,
    uint32_t positions,
    uint32_t hist,
    uint32_t& n,
    uint32_t& threshold,
    [[maybe_unused]] uint32_t scratch,
    bool implicit) {
    auto counts = words(hist);
    uint32_t bin = 2047, kept = 0;
#ifdef PAIRED_COUNTS
    auto hits = paired_counts::sum(counts[bin]);
    while (kept + hits < TOP) {
        kept += hits;
        hits = paired_counts::sum(counts[--bin]);
    }
    // The fast path only needs the crossing bin. A zero digit falls
    // back to the complete selector and needs all original counts.
    if (!bin) {
        for (uint32_t i = 0; i < 2048; ++i) {
            counts[i] = paired_counts::sum(counts[i]);
        }
        return false;
    }
    counts[bin] = hits;
#else
    while (kept + counts[bin] < TOP) {
        kept += counts[bin--];
    }
#endif
    if (kept + counts[bin] + 1024 > n || !bin) {
#ifdef ADAPTIVE_COMPACT
        if (bin) {
            adaptive_compact(scores, positions, hist, scratch, n, bin, kept, threshold, positions);
            n = TOP;
            return true;
        }
#endif
        return false;
    }
    const auto lo = bin << 21;
    auto keys = words(scores);
    auto ids = words(positions);
    uint32_t written = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const auto key = keys[i];
        if (key >= lo) {
            keys[written] = key;
            // With implicit positions the private counts are dead now.
            // Reuse their storage for the surviving positions.
            ids[written++] = implicit ? i : ids[i];
        }
    }
    n = written;
    threshold = lo - 1;
    return true;
}
#endif

#ifdef HANDOFF_TAIL
inline bool handoff_active() { return words(get_read_ptr(INFO))[0] >= 262144; }
inline bool exporting_tail() { return get_arg_val<uint32_t>(0) % SHARDS == SHARDS - 1 && handoff_active(); }
#endif
#ifdef TRIM_MERGE
// Use the private metadata page above its three consumed words, so
// neither processor can overwrite the other's list lengths with IDs.
inline uint32_t lengths(uint32_t shard) {
    static_assert(QUERIES == 8 && (SHARDS == 4 || SHARDS == 6));
    return get_read_ptr(INFO) + 512 + shard * 32;
}
#endif
#ifdef PRUNE_INDEX
#ifdef SCREEN_ROWS
// Each SFPU subvector stores its own maximum. For a positive cutoff,
// all negative inputs (including -0) compare below it as signed words.
// Leave negative cutoffs to the exact signed-magnitude path.
template <uint32_t First>
inline uint32_t screen(uint32_t input, const uint32_t* threshold) {
    uint32_t rows = 0;
#pragma GCC unroll 4
    for (uint32_t j = 0; j < 4; ++j) {
        auto p = words(input) + (PITCH + First + j) * 16;
#ifdef SCREEN_OCTETS
        // Up to four live chronological groups of eight per row.
        // Packed key j lands at a column congruent to j/8 modulo four.
        static_assert(PACKED_KEYS);
        const auto a = p[0], b = p[1], c = p[2], d = p[3];
        const auto lo = threshold[j];
        const int32_t floor = lo ^ 0x80000000u;
        auto bit = [](bool x, uint32_t pos) { return uint32_t(x) << pos; };
        const auto mask =
            floor < 0
                ? bit(ordered(a) > lo, 0) | bit(ordered(b) > lo, 1) | bit(ordered(c) > lo, 2) | bit(ordered(d) > lo, 3)
                : bit(static_cast<int32_t>(a) > floor, 0) | bit(static_cast<int32_t>(b) > floor, 1) |
                      bit(static_cast<int32_t>(c) > floor, 2) | bit(static_cast<int32_t>(d) > floor, 3);
        rows |= mask << (4 * j);
#else
#ifdef SCREEN_BANDS
        // SFPLOAD takes even and odd columns of each face separately.
        // The reduction includes the other face, so either bound covers
        // sixteen scores, in two chronological runs of eight.
        static_assert(PACKED_KEYS);
        const auto even = p[0], odd = p[1];
        const auto lo = threshold[j];
        const int32_t floor = lo ^ 0x80000000u;
        const auto any = floor < 0 ? uint32_t(ordered(even) > lo) | (uint32_t(ordered(odd) > lo) << 4)
                                   : uint32_t(static_cast<int32_t>(even) > floor) |
                                         (uint32_t(static_cast<int32_t>(odd) > floor) << 4);
#elif defined(ROW_MAX)
        const int32_t floor = threshold[j] ^ 0x80000000u;
        const auto any = uint32_t(floor < 0) | uint32_t(static_cast<int32_t>(p[0]) > floor);
#else
        const int32_t a = p[0], b = p[1], c = p[8], d = p[9];
        const int32_t floor = threshold[j] ^ 0x80000000u;
#ifdef GLOBAL_CUTOFF
        // A nonpositive bound can still reject an entire 32-key group.
        const auto any = floor < 0 ? (ordered(a) > threshold[j] || ordered(b) > threshold[j] ||
                                      ordered(c) > threshold[j] || ordered(d) > threshold[j])
                                   : (a > floor || b > floor || c > floor || d > floor);
#else
        const auto any =
            uint32_t(floor < 0) | uint32_t(a > floor) | uint32_t(b > floor) | uint32_t(c > floor) | uint32_t(d > floor);
#endif
#endif
        rows |= any << j;
#endif
    }
    return rows;
}
constexpr uint32_t screened_bands(uint32_t mask, uint32_t row) {
#ifdef SCREEN_OCTETS
    return (mask >> (4 * row)) & 15u;
#elif defined(SCREEN_BANDS)
    return (mask >> row) & 17u;
#else
    return (mask >> row) & 1u;
#endif
}
template <uint32_t First, uint32_t Input>
inline uint32_t candidates(uint32_t mask, uint32_t row, [[maybe_unused]] bool by_key) {
#ifdef KEY_MASKS
    if (by_key) {
        // Deferred pages have no live summary. Their exact scores will
        // be replayed after the aligned cutoff.
        return mask ? key_filter::mask(get_read_ptr(Input), First + row) : 0u;
    }
#endif
    return screened_bands(mask, row);
}
#endif
inline void consume(
    uint32_t r,
    uint32_t k,
    uint32_t first,
    uint32_t end,
    uint32_t keys,
    uint32_t out,
    uint32_t hist,
    uint32_t scratch,
    uint32_t input,
    uint32_t& used,
    uint32_t& threshold,
    Counters& perf,
    [[maybe_unused]] uint32_t bands = ~0u,
    [[maybe_unused]] bool by_key = false) {
    const auto scores = words(input);
    constexpr uint32_t capacity = (CHUNK + TOP) / 2;
    static_assert(capacity > TOP && capacity % 32 == 0);
    const auto limit = first + r + 1;
    const auto n = k >= limit ? 0 : (k + 32 <= limit ? 32 : limit - k);

    const auto ids = keys + capacity * 4;
    const auto floor = threshold;
    auto size = used;

#if defined(MAX_SCORES) && !defined(SCREEN_ROWS)
    // Each 32-key block has a maximum per SFPU lane. Only skip
    // complete intermediate blocks, since the last must finalize
    // selection even when this block contains no winners.
    if (n == 32 && k + 32 < end && floor) {
        const auto summary = scores + (r + PITCH) * 16;
        const auto a = summary[0], b = summary[1], c = summary[8], d = summary[9];
        if (ordered(a) <= floor && ordered(b) <= floor && ordered(c) <= floor && ordered(d) <= floor) {
            return;
        }
    }
#endif
    auto append = [&](uint32_t j, uint32_t bits, bool positive) {
#ifdef COMPACT_INDEX
        if (positive) {
            if (static_cast<int32_t>(bits) > static_cast<int32_t>(floor ^ 0x80000000u)) {
                words(keys)[size] = bits ^ 0x80000000u;
                words(ids)[size++] = k + j;
            }
            return;
        }
#endif
#ifdef PRELOAD_SCORES
        // Negative scores are in reverse unsigned order. Preserve -0
        // so the fallback also works on a positive cutoff's tail tile.
        const uint32_t stop = ~floor < 0x80000001u ? 0x80000001u : ~floor;
        if (bits >= stop) {
            return;
        }
#endif
        const auto key = ordered(bits);
        if (key > floor) {
            words(keys)[size] = key;
            words(ids)[size++] = k + j;
        }
    };
#ifdef IMPLICIT_FIRST
    // All finite keys beat the initial zero cutoff. Before the first
    // compaction their positions equal their offsets. Keep this row's
    // counts in the unused first 8 KiB of the candidate-ID region.
    static_assert(QUERIES <= 4 && capacity >= 2048);
    const bool initial = k < capacity;
    if (initial) {
        hist = ids;
        if (!k) {
            clear(hist);
        }
        // add_scores addresses its row at histogram base + 8192*r.
        add_scores(r, first, k, end, scores, keys, hist - r * 8192, size);
    }
#else
    constexpr bool initial = false;
#endif
#ifdef KEY_MASKS
    if (by_key) {
        // Enumerate in chronological order and apply the exact scalar
        // threshold. Compaction runs at the same 32-key boundaries.
        while (bands) {
            const auto j = __builtin_ctz(bands);
            append(j, scores[score_offset(r, j)], false);
            bands &= bands - 1;
        }
    }
    const bool plain = !by_key && !initial;
#else
    const bool plain = !initial;
#endif
    if (plain && PACKED_KEYS && n == 32) {
        auto scan = [&](bool positive) {
#if defined(TILED_SCAN) && defined(SCREEN_BANDS)
            // Tiled columns follow token order. The two maxima therefore
            // cover even and odd tokens, not alternate groups of eight.
            if (bands == 1 || bands == 16) {
#pragma GCC unroll 4
                for (uint32_t j = bands >> 4; j < 32; j += 2) {
                    append(j, scores[score_offset(r, j)], positive);
                }
                return;
            }
#endif
            for (uint32_t row = 0; row < 4; ++row) {
#ifdef SCREEN_OCTETS
                if (!(bands & (1u << row))) {
                    continue;
                }
#elif defined(SCREEN_BANDS)
                if (!(bands & ((row & 1) ? 16u : 1u))) {
                    continue;
                }
#endif
#ifdef PRELOAD_SCORES
#pragma GCC unroll 2
                for (uint32_t face = 0; face < 2; ++face) {
                    const auto j = row * 8 + face * 4;
                    const auto a = scores[score_offset(r, j)];
                    const auto b = scores[score_offset(r, j + 1)];
                    const auto c = scores[score_offset(r, j + 2)];
                    const auto d = scores[score_offset(r, j + 3)];
                    append(j, a, positive);
                    append(j + 1, b, positive);
                    append(j + 2, c, positive);
                    append(j + 3, d, positive);
                }
#else
#pragma GCC unroll 8
                for (uint32_t bank = 0; bank < 8; ++bank) {
                    const auto x = score_offset(r, row * 8 + bank);
                    append(row * 8 + bank, scores[x], positive);
                }
#endif
            }
        };
#ifdef COMPACT_INDEX
        if (floor >= 0x80000000u) {
            scan(true);
        } else
#endif
        {
            scan(false);
        }
    } else if (plain) {
        for (uint32_t j = 0; j < n; ++j) {
            const auto c = score_column(j, PACKED_KEYS && k + 32 <= end);
            append(j, scores[(c / 16) * 256 + r * 16 + c % 16], false);
        }
    }
#ifdef DETACH_AT
    // The two data movers have separate, sticky flags. Only report
    // pressure in the shared tail. No effect on the selection itself.
    if (size >= DETACH_AT && k >= MULTICAST_AFTER) {
        words(get_read_ptr(INFO) + BUSY_FLAGS)[r / 4] = 1;
    }
#endif
    const bool last = k + 32 >= end;
#ifdef HANDOFF_TAIL
    if (last && exporting_tail()) {
        // Publish the true length without padding or rearranging either
        // side of this row. A reducer will perform the terminal selection.
        words(lengths(SHARDS - 1))[r] = size;
        used = size;
        return;
    }
#endif
    if (size > capacity - 32 || last) {
#ifdef NEMO_IDLE_BINS
        // Compaction can rewrite the list and any of the four rows
        // of histogram storage. Nothing prepared so far is reusable.
        perf.bins.checkpoint = 0;
#endif
        const auto selection = stamp();

#if defined(FAST_TAIL) || defined(NEMO_FUSED_WINDOW) || defined(NEMO_DIRECT_RANK)
        // No ranking pass is necessary when every entry is forwarded.
        // The explicit IDs already have exactly the expected order.
#if defined(NEMO_FUSED_WINDOW) || defined(NEMO_DIRECT_RANK)
        if (last && size <= TOP && !initial && handoff_active()) {
#else
        if (last && size <= TOP) {
#endif
            const auto limit = (size + 7) & ~7u;
            if (limit) {
                noc_async_read(get_noc_addr(ids), out, limit * 4);
                noc_async_read_barrier();
                invalidate_l1_cache();
            }
            words(lengths(get_arg_val<uint32_t>(0) % SHARDS))[r] = limit;
            for (uint32_t j = size; j < limit; ++j) {
                words(keys)[j] = 0;
                words(out)[j] = 0;
            }
            used = size;
            perf.selection += stamp() - selection;
            return;
        }
#endif
        if (!initial) {
            clear(hist);
#ifdef PAIRED_COUNTS
            static_assert(capacity == 4096);
            if (!last) {
                paired_counts::build(words(keys), reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hist), size);
            } else
#endif
            {
                for (uint32_t j = 0; j < size; ++j) {
                    add(hist, words(keys)[j]);
                }
            }
        }
#ifdef COMPACT_INDEX
        if (!last && compact(keys, ids, hist, size, threshold, scratch, initial)) {
            used = size;
            perf.selection += stamp() - selection;
            return;
        }
#endif
#ifdef ADAPTIVE_FINAL
        if (last && size > TOP) {
            // The original selector stops immediately on an exactly
            // filled bucket. Preserve that case and its emission order.
            auto counts = words(hist);
            uint32_t bin = 2047, above = 0;
            while (bin && above + counts[bin] < TOP) {
                above += counts[bin--];
            }
            if (bin && counts[bin] > 1024 && above + counts[bin] > TOP) {
                adaptive_compact(keys, ids, hist, scratch, size, bin, above, threshold, out);
                words(lengths(get_arg_val<uint32_t>(0) % SHARDS))[r] = TOP;
                used = size;
                perf.selection += stamp() - selection;
                return;
            }
        }
#endif
        select<false, true>(keys, out, scratch, size, 0, hist, last && SHARDS == 1, initial ? 0 : ids);
#ifdef SHARED_CUTOFF
        // A shard may now retain fewer than TOP winners. Fill unused
        // merge entries with ordered key zero, below every finite score.
        if (last) {
#ifdef TRIM_MERGE
            const auto limit = size >= TOP ? TOP : ((size + 7) & ~7u);
            words(lengths(get_arg_val<uint32_t>(0) % SHARDS))[r] = limit;
#else
            constexpr auto limit = TOP;
#endif
            for (uint32_t j = size; j < limit; ++j) {
                words(keys)[j] = 0;
                words(out)[j] = 0;
            }
        }
#endif
        if (!last) {
            noc_async_read(get_noc_addr(out), ids, TOP * 4);
            auto cutoff = words(keys)[0];
            for (uint32_t j = 1; j < TOP; ++j) {
                const auto key = words(keys)[j];
                cutoff = cutoff < key ? cutoff : key;
            }
            size = TOP;
            threshold = cutoff;
            noc_async_read_barrier();
        }
        perf.selection += stamp() - selection;
    }
    used = size;
}
#endif

}  // namespace pf
