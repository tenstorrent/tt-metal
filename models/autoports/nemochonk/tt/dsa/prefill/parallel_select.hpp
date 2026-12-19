// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "selection.hpp"
#ifdef NEMO_FOUR_SCATTER
#include "four_scatter.hpp"
#endif

namespace pf {
static_assert(QUERIES == 4 && SHARDS == 4 && LOCAL_ROWS == 1 && TOKENS == EPOCH);
constexpr uint32_t SELECT_GATE = 6;
constexpr uint32_t ROW_SIZE = 32768, BINS = 8192;

#ifdef NEMO_WIDE_DIRECT
// A full group has four raw rows on each worker. Until the owners
// return the reads, keep two in SORT, one above IQ (4 tiles in SUMS)
// and one above the tie list in the inactive decode staging buffer.
// All three bases are identical on the 96 workers. After the release
// barrier and IDS publication the attention pass can use SUMS again.
constexpr uint32_t wide_end = 49152;
constexpr uint32_t tie_bytes = 2 * wide_end;
static_assert(2 * wide_end <= 128 * 1024 && wide_end + 16384 <= 64 * 1024);
static_assert(tie_bytes + wide_end <= 72 * 2048);
static_assert(4 * BINS + wide_end * 4 + 4 * BINS == 256 * 1024);
inline uint32_t wide_row(uint32_t row) {
    if (row < 2) {
        return get_read_ptr(SORT) + row * wide_end;
    }
    return row == 2 ? get_read_ptr(SUMS) + 16384 : get_read_ptr(58) + tie_bytes;
}
#endif

// Sum only through the crossing digit, retaining both components of the
// exclusive sums. The left half precedes the right half in both arrays.
struct Partition {
    uint32_t digit, wins, ties, left_wins, left_ties;
    bool exact;
};
inline Partition split_bin(uint32_t counts) {
    auto a = words(counts), b = words(counts + BINS), c = words(counts + 2 * BINS), d = words(counts + 3 * BINS);
    uint32_t digit = 2047, wins = 0, left = 0;
    for (;;) {
        const auto lower = a[digit] + b[digit];
        const auto size = lower + c[digit] + d[digit];
        if (wins + size >= TOP) {
            const bool exact = wins + size == TOP;
            return {digit, wins, size, left + (exact ? lower : 0), lower, exact};
        }
        left += lower;
        wins += size;
        --digit;
    }
}

template <bool Right>
inline void scatter(uint32_t scores, uint32_t output, uint32_t scratch, uint32_t first, uint32_t last, Partition p) {
    uint32_t winner = Right ? p.left_wins : 0;
    uint32_t tie = Right ? p.left_ties : 0;
    auto keys = words(scores), selected = words(output);
    auto ties = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
    const auto lo = p.digit << 21;
#ifdef FAST_SCATTER
    // Once the crossing digit is known, all four incoming histograms
    // are free. Keep independent counts for the left and right halves.
    const auto counts = scratch - (Right ? 2 : 3) * BINS;
    if (!p.exact) {
        clear(counts, 256);
    }
    auto hist = words(counts);
    const auto emit = [&](uint32_t key, uint32_t index) {
        if (key >= lo) {
            if (!p.exact && coarse(key) == p.digit) {
                const auto d = (key >> 13) & 255;
                ties[tie++] = index;
                hist[d] = hist[d] + 1;
            } else {
                selected[winner++] = index;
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
#else
    if (p.exact) {
        for (uint32_t k = first; k < last; ++k) {
            if (keys[k] >= lo) {
                selected[winner++] = k;
            }
        }
    } else {
        for (uint32_t k = first; k < last; ++k) {
            const auto key = keys[k];
            if (key >= lo) {
                if (coarse(key) == p.digit) {
                    ties[tie++] = k;
                } else {
                    selected[winner++] = k;
                }
            }
        }
    }
#endif
}

// After the four-worker barrier all score and histogram rows are
// immutable. Sem 6 is private to the two local processors. Sem 4 remains
// free for the all-shard release after both reads have completed.
template <bool Right>
inline void parallel_select(uint32_t id, uint32_t first, uint32_t local) {
    const auto row = id % SHARDS;
    const auto end = first + QUERIES;
    const auto n = first + row + 1;
    [[maybe_unused]] const auto mid = boundary(end, 2);
    const auto gate = words(get_semaphore(SELECT_GATE));
    const auto hist = get_read_ptr(CUTOFF);
    const auto scores = hist + ROW_SIZE;
#ifdef NEMO_WIDE_DIRECT
    const auto raw = end > ROW_SIZE ? wide_row(row) : get_read_ptr(SORT) + row * ROW_SIZE;
    const auto counts = scores + 4 * wide_end;
    const auto scratch = get_read_ptr(58);
#else
    const auto raw = get_read_ptr(SORT) + row * ROW_SIZE;
    const auto counts = scores + 4 * ROW_SIZE;
    const auto scratch = counts + 4 * BINS;
#endif
    if constexpr (Right) {
        noc_semaphore_set(gate, 1);
    } else {
        noc_semaphore_wait(gate, 1);
    }
    for (uint32_t j = Right ? 2 : 0; j < (Right ? 4 : 2); ++j) {
        const auto xy = get_arg_val<uint32_t>(9 + id - row + j);
        auto peer = [xy](uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); };
        const auto lo = boundary(end, j);
        const auto hi = j == 3 ? n : boundary(end, j + 1);
        noc_async_read(peer(raw), scores + lo * 4, (hi - lo) * 4);
        noc_async_read(peer(hist + row * BINS), counts + j * BINS, BINS);
    }
    noc_async_read_barrier();
    auto shared = words(counts);
#ifdef NEMO_FOUR_SCATTER
    if constexpr (Right) {
        noc_semaphore_wait(gate, 2);
        invalidate_l1_cache();
        uint32_t winner[4], tie[4];
        const auto p = quarters::divide(shared, winner, tie);
        for (uint32_t j = 0; j < 4; ++j) {
            const auto task = words(quarters::descriptor(counts, j));
            task[0] = scores;
            task[1] = local;
            task[2] = scratch;
            task[3] = boundary(end, j);
            task[4] = j == 3 ? n : boundary(end, j + 1);
            task[5] = winner[j];
            task[6] = tie[j];
            task[7] = p.digit;
            task[8] = p.exact;
#ifdef NEMO_ZERO_SCATTER
            task[9] = p.wins;
#endif
        }
        asm volatile("fence" ::: "memory");
        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, quarters::descriptor(counts, 1));
        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, quarters::descriptor(counts, 2));
        noc_semaphore_set(gate, 3);
        quarters::run(quarters::descriptor(counts, 3));
        noc_semaphore_wait(gate, 4);
        (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
        (void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
        invalidate_l1_cache();
        if (!p.exact) {
#ifdef NEMO_ZERO_SCATTER
            if (p.digit == quarters::zero_digit) {
                uint32_t low = 0;
                for (uint32_t j = 0; j < 4; ++j) {
                    low |= words(quarters::descriptor(counts, j))[10];
                }
                if (low) {
                    // A nonzero low part invalidates only the provisional
                    // tie suffix. Rebuild all candidates in input order and
                    // resume the unmodified radix passes after the winners.
                    auto candidates = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(scratch);
                    uint32_t keep = 0;
                    for (uint32_t k = 0; k < n; ++k) {
                        if (coarse(words(scores)[k]) == p.digit) {
                            candidates[keep++] = k;
                        }
                    }
                    select<true, false, uint16_t, true>(scores, local, scratch, keep, p.wins, counts, true);
                }
                return;
            }
#endif
            for (uint32_t d = 0; d < 256; ++d) {
                shared[d] = shared[d] + shared[2048 + d] + shared[4096 + d] + shared[6144 + d];
            }
            select<true, false, uint16_t, true, true>(scores, local, scratch, p.ties, p.wins, counts, true);
        }
    } else {
        noc_semaphore_set(gate, 2);
        noc_semaphore_wait(gate, 3);
        invalidate_l1_cache();
        quarters::run(quarters::descriptor(counts, 0));
        noc_semaphore_set(gate, 4);
    }
#else
    if constexpr (Right) {
        noc_semaphore_wait(gate, 2);
        invalidate_l1_cache();
        const auto p = split_bin(counts);
        shared[0] = p.digit;
        shared[1] = p.exact;
        noc_semaphore_set(gate, 3);
        scatter<true>(scores, local, scratch, mid, n, p);
        noc_semaphore_wait(gate, 4);
        invalidate_l1_cache();
        if (!p.exact) {
#ifdef FAST_SCATTER
            auto left = words(counts + BINS);
            auto right = words(counts + 2 * BINS);
            for (uint32_t d = 0; d < 256; ++d) {
                shared[d] = left[d] + right[d];
            }
            select<true, false, uint16_t, true, true>(scores, local, scratch, p.ties, p.wins, counts, true);
#else
            select<true, false, uint16_t, true>(scores, local, scratch, p.ties, p.wins, counts, true);
#endif
        }
    } else {
        noc_semaphore_set(gate, 2);
        noc_semaphore_wait(gate, 3);
        invalidate_l1_cache();
        const Partition p{shared[0], 0, 0, 0, 0, bool(shared[1])};
        scatter<false>(scores, local, scratch, 0, mid, p);
        noc_semaphore_set(gate, 4);
    }
#endif
}
}  // namespace pf
