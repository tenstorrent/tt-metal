// SPDX-License-Identifier: Apache-2.0
#include "selection.hpp"
#ifdef NEMO_FOUR_CONSUME
#include "four_consume.hpp"
#endif
#ifdef PARALLEL_SELECT
#include "parallel_select.hpp"
#endif
#ifdef SHARED_CUTOFF
#include "cutoff.hpp"
#ifdef SAMPLE_THRESHOLD
#include "pilot.hpp"
#endif
#endif
#ifdef MASK_PAIRS
#include "mask_pairs.hpp"
#endif
#ifdef NEMO_RESIDENT_FOUR
#include "resident_four_io.hpp"
#endif
#include "merge.hpp"
#ifdef OWN_QUERIES
#include "owner.hpp"
#endif
#include "ckernel.h"
#include "ckernel_defs.h"

namespace pf {
#ifdef SHORT_DIRECT
static_assert(ALL_HEADS && LOCAL_ROWS == 1 && TOKENS == EPOCH);
static_assert((QUERIES == 2 || QUERIES == 4) && SHARDS <= 4);
inline uint32_t row_base(uint32_t i) { return get_write_ptr(SORT) + i * (131072 / QUERIES); }

// The owners read their full raw rows from the same local slots
// on every shard. No shard can release these slots before the last read.
inline void exchange_short(uint32_t id, uint32_t first, uint32_t nr, uint32_t local) {
    const auto sem = get_semaphore(5);
    const auto row = id % SHARDS;
#ifdef SPLIT_DIRECT
    // The inter-shard barrier below separates this local handoff
    // from reuse of semaphore 4 to release the shared score lists.
    if (split_direct(first + nr, nr)) {
        auto gate = words(get_semaphore(4));
        noc_semaphore_wait(gate, 1);
        noc_semaphore_set(gate, 0);
    }
#endif
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(9 + id - row + j);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
    for (uint32_t j = 0; j < SHARDS; ++j) {
        noc_semaphore_inc(peer(j, sem), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(words(sem), SHARDS);
    if (row < nr && first + row >= TOP) {
#ifdef PARALLEL_SELECT
        if (split_direct(first + nr, nr)) {
            parallel_select<true>(id, first, local);
            release_winners(id);
            return;
        }
#endif
        const auto hist = get_write_ptr(CUTOFF);
        static_assert((QUERIES + SHARDS) * 8192 + 131072 + 65536 <= 262144);
        const auto scores = hist + QUERIES * 8192;
        const auto counts = scores + 131072;
        const auto scratch = counts + SHARDS * 8192;
        const auto end = first + nr;
        for (uint32_t j = 0; j < SHARDS; ++j) {
            const auto lo = boundary(end, j);
            const auto hi = boundary(end, j + 1);
            const auto last = first + row + 1;
            const auto n = (last < hi ? last : hi) - lo;
            noc_async_read(peer(j, row_base(row)), scores + lo * 4, n * 4);
            noc_async_read(peer(j, hist + row * 8192), counts + j * 8192, 8192);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t d = 0; d < 2048; ++d) {
            uint32_t sum = 0;
            for (uint32_t j = 0; j < SHARDS; ++j) {
                sum += words(counts + j * 8192)[d];
            }
            words(counts)[d] = sum;
        }
        select<true, false, uint16_t>(scores, local, scratch, first + row + 1, 0, counts, true);
    }
    release_winners(id);
}
#elif defined(DIRECT_MERGE)
// Two rows per worker at four queries, two context shards. Interleave
// query 0 with 2 and 1 with 3. In each pair, the locally owned row
// starts at its final offset and its partner occupies the outgoing slot.
// The lower shard is rounded upwards so both halves fit in either slot.
static_assert(ALL_HEADS && LOCAL_ROWS == 2 && TOKENS == EPOCH);
inline uint32_t row_base(uint32_t i) { return i % 2 ? get_write_ptr(CUTOFF) + 128 * 1024 : get_write_ptr(SORT); }

#ifdef THIRD_DIRECT
// Two owners exchange one row pair in each direction. The helper
// supplies the last contiguous score stripe to both. A row has at
// most 32768 positions and the first two stripes have equal length.
inline void exchange_scores(uint32_t id, uint32_t first, uint32_t count, uint32_t local) {
    const auto range = direct_mid(first + count);
    const auto rank = direct_rank(id);
    const auto group = direct_group(id);
    const auto hist = get_write_ptr(CUTOFF);
    const auto tmp = hist + 32768;
    const auto counts = histogram_base(local);
    const auto gate = words(get_semaphore(4));
    const auto sem = get_semaphore(5);
    static_assert(2 * direct_mid(32768) * 4 <= 96 * 1024);
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto worker = id - id % SHARDS + (j < 2 ? 2 * group + j : 4 + group);
        const auto xy = get_arg_val<uint32_t>(9 + worker);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
    noc_semaphore_wait(gate, 1);
    invalidate_l1_cache();
    // Both remote DATA buffers are out of the index tilizer before
    // counts can be published. A second-phase signal is worth one,
    // so two early senders cannot hide a missing phase of four.
    for (uint32_t j = 0; j < 3; ++j) {
        if (j != rank) {
            noc_semaphore_inc(peer(j, sem), 4);
        }
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait_min(words(sem), 8);
    for (uint32_t j = 0; j < 2; ++j) {
        if (j == rank) {
            continue;
        }
        const auto target = counts + (rank == 2 ? 16384 : 0);
        noc_async_write(hist + j * 16384, peer(j, target), 16384);
        for (uint32_t r = 0; r < 2; ++r) {
            const auto row = row_base(r);
            const auto dst = rank == 2 ? row + range * 8 : tmp + r * range * 4;
            const auto bytes = rank == 2 ? ((first + count + 31) / 32 * 32 - 2 * range) * 4 : range * 4;
            noc_async_write(row + j * range * 4, peer(j, dst), bytes);
        }
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < 2; ++j) {
        if (j != rank) {
            noc_semaphore_inc(peer(j, sem), 1);
        }
    }
    noc_async_atomic_barrier();
    if (rank < 2) {
        noc_semaphore_wait_min(words(sem), 10);
        invalidate_l1_cache();
        for (uint32_t r = 0; r < 2; ++r) {
            const auto offset = (1 - rank) * range * 4;
            noc_async_read(get_noc_addr(tmp + r * range * 4), row_base(r) + offset, range * 4);
        }
        // Both local histograms overlap selection scratch. Finish
        // reducing them before either processor can start selection.
        const auto mine = words(hist + rank * 16384);
        auto result = words(counts);
        const auto last = words(counts + 16384);
#pragma GCC unroll 4
        for (uint32_t i = 0; i < 4096; ++i) {
            result[i] = mine[i] + result[i] + last[i];
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
    }
    noc_semaphore_set(gate, 2);
    if (rank < 2) {
        select_direct<0>(id, first, count, local, hist, get_write_ptr(SORT));
    }
    noc_semaphore_wait(gate, 3);
    invalidate_l1_cache();
}
#else
inline void exchange_scores(uint32_t id, uint32_t first, uint32_t count, uint32_t local) {
    const auto mid = direct_mid(first + count);
    const auto hist = get_write_ptr(CUTOFF);
    const auto tmp = hist + 32768;
    const auto xy = get_arg_val<uint32_t>(9 + (id ^ 1));
    const auto peer = [&](uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); };
    const auto sem = get_semaphore(5);
    const auto sync = [&](uint32_t tick) {
        noc_semaphore_inc(peer(sem), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait_min(words(sem), tick);
    };
    const auto mine = (id % 2) * 2;
    const auto theirs = 2 - mine;
#ifdef SPLIT_DIRECT
    const auto remote_hist = histogram_base(local);
    const auto gate = words(get_semaphore(4));
    noc_semaphore_wait(gate, 1);
    invalidate_l1_cache();
#else
    const auto remote_hist = local + 2 * TOP * 4;
#endif
#ifdef EARLY_DIRECT
    constexpr uint32_t offset = 1;
    sync(offset);
#else
    constexpr uint32_t offset = 0;
#endif
    // The peer's temporary buffer and upper ID slots stay idle throughout
    // score ingestion. Only receive once its complete row is available.
    noc_async_write(hist + theirs * 8192, peer(remote_hist), 16384);
    for (uint32_t i = 0; i < 2; ++i) {
        const auto outgoing = row_base(i) + (id % 2 ? 0 : mid * 4);
        noc_async_write(outgoing, peer(tmp), mid * 4);
        noc_async_write_barrier();
        sync(offset + 1 + 2 * i);
        noc_async_read(get_noc_addr(tmp), outgoing, mid * 4);
        auto local_counts = words(hist + (mine + i) * 8192);
        auto counts = words(remote_hist + i * 8192);
        invalidate_l1_cache();
        for (uint32_t j = 0; j < 2048; ++j) {
            counts[j] = counts[j] + local_counts[j];
        }
        noc_async_read_barrier();
        if (i == 0) {
            sync(offset + 2);
        }
    }
    invalidate_l1_cache();
#ifdef SPLIT_DIRECT
    noc_semaphore_set(gate, 2);
    select_direct<0>(id, first, count, local, hist, get_write_ptr(SORT));
    noc_semaphore_wait(gate, 3);
    invalidate_l1_cache();
#else
    // Both merged rows are contiguous. Select straight into their output
    // slots, leaving 128 KiB for candidates, even in the all-tie case.
    for (uint32_t i = 0; i < 2; ++i) {
        select<true>(row_base(i), local + i * TOP * 4, hist, first + mine + i + 1, 0, remote_hist + i * 8192, true);
    }
#endif
}
#endif
#endif

#ifdef PROBE_INDEX
inline void probe(uint32_t origin, uint32_t k, uint32_t row) {
    if (row >= QUERIES) {
        return;
    }
    const auto trace = TensorAccessor(pa, get_arg_val<uint32_t>(13 + WORKERS), 512);
    const auto dst = trace.get_noc_addr((origin + k) / 32);
    for (uint32_t h = 0; h < 4; ++h) {
        const auto y = PITCH * h + row;
        const auto src = get_read_ptr(LOGITS) + (y / 16) * 2048 + (y % 16) * 64;
        noc_async_write(src, dst + h * 128, 64);
        noc_async_write(src + 1024, dst + h * 128 + 64, 64);
    }
    noc_async_write_barrier();
}
#endif

inline void index(
    uint32_t origin,
    uint32_t first,
    uint32_t end,
    uint32_t nr,
    uint32_t positions,
    Counters& perf,
    bool direct = false,
    uint32_t dump_row = QUERIES) {
    constexpr uint32_t bytes = (CHUNK + TOP) * 4;
    // Place the first half of the score rows in SORT (128 KiB), the
    // second half at the high end of CUTOFF (256 KiB). Histograms, the
    // two sets of winners and one full row of candidates grow from below.
    constexpr uint32_t half = (QUERIES + 1) / 2;
    static_assert(half * bytes <= 64 * 2048);
    static_assert(QUERIES * 8192 + TOP * 8 + bytes * (1 + QUERIES - half) <= 64 * 4096);
    const auto hist = get_write_ptr(CUTOFF);
    const auto data = get_write_ptr(SORT);
    auto row_addr = [&](uint32_t r) {
#ifdef DIRECT_MERGE
        if (direct) {
#ifdef SHORT_DIRECT
#ifdef NEMO_WIDE_DIRECT
            if (origin + first + nr > ROW_SIZE) {
                return wide_row(r);
            }
#endif
            return row_base(r);
#else
            return row_base(r) + (r / 2) * direct_mid(origin + first + nr) * 4;
#endif
        }
#endif
        return r < half ? data + bytes * r : hist + 64 * 4096 - (QUERIES - r) * bytes;
    };
    // Compact selection only needs the first histogram. For eight
    // simultaneous rows its unused neighbours hold temporary positions.
    if constexpr (QUERIES == 8) {
        positions = hist + 8192;
    }
#ifdef SPLIT_SUFFIX
    const auto scratch = hist + suffix::lower;
#else
    const auto scratch = hist + (SPLIT_INDEX_ROWS ? 5 : QUERIES + (QUERIES == 8)) * 8192;
#endif
    uint32_t sizes[QUERIES] = {};
#ifdef PRUNE_INDEX
    if (!direct) {
        // Retain explicit positions for the survivors. Once a row fills and
        // is reduced, the smallest retained key bounds all future cutoffs.
        // Equal later keys also lose because the order is chronological.
        uint32_t threshold[QUERIES] = {};
#ifdef ALIGN_CUTOFF
        const auto id = get_arg_val<uint32_t>(0);
#ifdef DEFER_TAIL
        DeferredBound pending;
#endif
        const auto lag = cutoff_lag(id, get_arg_val<uint32_t>(RANK_ARG), origin + first + nr, nr);
#endif
        const auto begin = stamp();
        const auto previous = perf.selection;
#ifdef SPLIT_SUFFIX
        // NCRISC owns the upper half of each complete compact scan.
        const auto split = nr == QUERIES;
        const auto local_rows = split ? suffix::half : nr;
#else
        constexpr bool split = SPLIT_INDEX_ROWS;
        const auto local_rows = split && nr > 4 ? 4u : nr;
#endif
#ifdef SAMPLE_THRESHOLD
        pilot_bound<0>(id, origin + first + nr, nr, threshold, [](uint32_t, uint32_t) {});
#endif
#if defined(SPLIT_SUFFIX) && defined(SHORT_SCAN)
        uint32_t wait = 0;
#endif
#ifdef MASK_PAIRS
        const auto paired_end = mask_pairs::limit(origin + first + nr, nr, first, end);
#ifdef NEMO_RESIDENT_FOUR
        const auto rank = get_arg_val<uint32_t>(RANK_ARG);
        const auto start = origin + first - group_start(0, id) - QUERIES * rank;
        const auto active = resident_four::active(start, valid_rows(get_read_ptr(INFO)));
        const auto split_at = active ? shared_begin(start, id % SHARDS) - origin : ~0u;
#endif
#endif
        for (uint32_t k = 0; k < end; k += 32) {
#ifdef MASK_PAIRS
#ifdef NEMO_RESIDENT_FOUR
            if (k == split_at) {
                const auto p = resident_four::plan(id, rank, start);
                resident_four::write(p, first, end, sizes, threshold, perf);
                k = p.hi - origin - 32;
                continue;
            }
            // The shared start may be odd relative to the local shard.
            // Keep a last leading single and a first trailing single
            // out of paired reads so no pair crosses either boundary.
            if (k < paired_end && k + 32 != split_at && !(k & 32u)) {
#else
            if (k < paired_end) {
#endif
#ifdef NEMO_IDLE_BINS
                idle_bins::prepare<LOGITS>(k, origin + first + nr, sizes, perf.bins);
#endif
                cb_wait_front(LOGITS, 2);
                mask_pairs::consume_pair<0>(k, first, end, data, hist, sizes, threshold, perf);
                if (!((k + 64) & 2047u)) {
#ifdef NEMO_IDLE_BINS
                    share_cutoff<0>(id, k + 64, origin + first + nr, nr, sizes, threshold, &perf.bins);
#else
                    share_cutoff<0>(id, k + 64, origin + first + nr, nr, sizes, threshold);
#endif
                }
                k += 32;
                continue;
            }
#endif
#if defined(SPLIT_SUFFIX) && defined(SHORT_SCAN)
            const auto before = stamp();
#endif
            cb_wait_front(LOGITS, 1);
#if defined(SPLIT_SUFFIX) && defined(SHORT_SCAN)
            wait += stamp() - before;
#endif
            invalidate_l1_cache();
#ifdef KEY_MASKS
            const bool by_key = key_filter::enabled(origin + first + nr, nr) && k + 32 < end && k + 32 <= first + 1;
#else
            constexpr bool by_key = false;
#endif
#ifdef SCREEN_ROWS
            const auto wanted =
#ifdef ALIGN_CUTOFF
                defer_tile<0>(k, lag, get_read_ptr(LOGITS)) ? 0u :
#endif
                !by_key && k + 32 < end && k + 32 <= first + 1 ? screen<0>(get_read_ptr(LOGITS), threshold)
                                                               : ~0u;
#endif
            for (uint32_t r = 0; r < local_rows; ++r) {
#ifdef SCREEN_ROWS
                const auto bands = candidates<0, LOGITS>(wanted, r, by_key);
                if (!bands) {
                    continue;
                }
#else
                constexpr auto bands = ~0u;
#endif
                consume(
                    r,
                    k,
                    first,
                    end,
                    row_addr(r),
                    positions + r * TOP * 4,
                    hist,
                    scratch,
                    get_read_ptr(LOGITS),
                    sizes[r],
                    threshold[r],
                    perf,
                    bands,
                    by_key);
            }
#ifdef PROBE_INDEX
            probe(origin, k, dump_row);
#endif
            cb_pop_front(LOGITS, 1);
#ifdef ALIGN_CUTOFF
#ifdef DEFER_TAIL
            share_cutoff<0>(id, k + 32, origin + first + nr, nr, sizes, threshold, &pending);
#else
            aligned_cutoff<0>(id, k + 32, origin + first + nr, nr, sizes, threshold, lag, perf);
#endif
#elif defined(SHARED_CUTOFF)
            share_cutoff<0>(get_arg_val<uint32_t>(0), k + 32, origin + first + nr, nr, sizes, threshold);
#endif
        }
        if (split) {
#if defined(SPLIT_SUFFIX) && defined(SHORT_SCAN)
            auto timing = words(get_read_ptr(INFO) + 1024);
            timing[6] = wait;
            timing[7] = stamp() - begin - wait;
#endif
            auto done = words(get_semaphore(4));
            noc_semaphore_wait(done, 1);
            noc_semaphore_set(done, 0);
            invalidate_l1_cache();
        }
        perf.gather += stamp() - begin - (perf.selection - previous);
    }
#endif
#if !defined(PRUNE_INDEX) || defined(DIRECT_MERGE)
#ifdef PRUNE_INDEX
    if (direct)
#endif
    {
        const uint32_t step = direct && (SPLIT_INDEX_ROWS || split_direct(origin + end, nr)) ? 2 : 1;
        for (uint32_t base = 0; base < end;) {
            const auto begin = stamp();
            for (uint32_t r = 0; r < nr; r += step) {
                const auto counts = hist + r * 8192;
                clear(counts);
                auto a = words(row_addr(r));
                for (uint32_t j = 0; j < sizes[r]; ++j) {
                    add(counts, a[j]);
                }
            }
            // Only later stripes need to reserve room for TOP carried winners.
#ifdef FULL_STRIPE
            const auto room = base ? CHUNK : CHUNK + TOP;
#else
            constexpr auto room = CHUNK;
#endif
            const auto high = !direct && base + room < end ? base + room : end;
#ifdef SHORT_SCAN
            uint32_t stall = 0, consume_time = 0;
#endif
            for (uint32_t k = base; k < high; k += 32) {
#ifdef SHORT_SCAN
                const auto before = stamp();
#endif
                cb_wait_front(LOGITS, 1);
#ifdef SHORT_SCAN
                const auto ready = stamp();
                stall += ready - before;
#endif
                invalidate_l1_cache();
                const auto scores = words(get_read_ptr(LOGITS));
#ifdef NEMO_FOUR_CONSUME
                if (four_consume::active(direct && step == 2, end)) {
                    if (!k) {
                        const auto addr = get_read_ptr(INFO) + 1536;
                        const auto task = words(addr);
                        task[0] = get_read_ptr(LOGITS);
                        task[1] = row_addr(0);
                        task[2] = hist;
                        asm volatile("fence" ::: "memory");
                        ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, addr);
                        ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, addr);
                    }
                    if (k + 32 <= first + 1) {
                        four_consume::page<0>(scores, words(row_addr(0)) + k, words(hist));
                    } else {
                        auto offset = k;
                        add_scores(0, first, k, end, scores, row_addr(0), hist, offset);
                    }
                    if (k + 32 >= end) {
                        // No lagged tile remains. Finish both trailing rows
                        // before publishing scores or using the scatter mailboxes.
                        (void)ckernel::mailbox_read(ckernel::ThreadId::UnpackThreadId);
                        (void)ckernel::mailbox_read(ckernel::ThreadId::PackThreadId);
                        invalidate_l1_cache();
                        for (uint32_t r = 2; r < 4; ++r) {
                            auto offset = k;
                            add_scores(r, first, k, end, scores, row_addr(r), hist, offset);
                        }
                    }
                } else
#elif defined(INTERLEAVE_ROWS)
                if (direct && step == 2 && nr == 4 && k + 32 <= first + 1) {
                    add_row_pair<0>(scores, row_addr(0), row_addr(2), hist, sizes[0]);
                    sizes[0] += 32;
                    sizes[2] += 32;
                } else
#endif
                {
                    for (uint32_t r = 0; r < nr; r += step) {
                        add_scores(r, first, k, end, scores, row_addr(r), hist, sizes[r]);
                    }
                }

#ifdef PROBE_INDEX
                probe(origin, k, dump_row);
#endif
                cb_pop_front(LOGITS, 1);
#ifdef SHORT_SCAN
                consume_time += stamp() - ready;
#endif
            }
#ifdef SHORT_SCAN
            auto timing = words(get_read_ptr(INFO) + 1024);
            timing[6] = stall;
            timing[7] = consume_time;
#endif
            const auto done = stamp();
            if (direct) {
                perf.gather += done - begin;
                return;
            }
            for (uint32_t r = 0; r < nr; ++r) {
                select(
                    row_addr(r),
                    positions + r * TOP * 4,
                    scratch,
                    sizes[r],
                    base,
                    hist + r * 8192,
                    SHARDS == 1 && high == end);
                sizes[r] = TOP;
            }
            perf.gather += done - begin;
            perf.selection += stamp() - done;
            base = high;
        }
    }
#endif
    if constexpr (SHARDS > 1) {
#ifdef HANDOFF_TAIL
        // The original eight candidate rows are already in place, and
        // both selectors have finished setting their four lengths.
        if (exporting_tail()) {
            return;
        }
#endif
        // Compact winning keys and their absolute IDs into SORT. Row zero
        // is already in place. For eight queries, the destination of
        // row 2 overlaps the source of row 1. Finish early reads first.
        static_assert(QUERIES * TOP * 8 <= (QUERIES == 8 ? 64 * 2048 : bytes));
        for (uint32_t r = 1; r < nr; ++r) {
            noc_async_read(get_noc_addr(row_addr(r)), data + r * TOP * 8, TOP * 4);
            if constexpr (QUERIES == 8) {
                if (r < 4) {
                    noc_async_read_barrier();
                }
            }
        }
        for (uint32_t r = 0; r < nr; ++r) {
            auto target = words(data + r * TOP * 8 + TOP * 4);
            auto source = words(positions + r * TOP * 4 + (SPLIT_INDEX_ROWS && r >= 4 ? 32768 : 0));
            auto n = length(first + r + 1 < end ? first + r + 1 : end);
#ifdef TRIM_MERGE
            const auto available = words(lengths(get_arg_val<uint32_t>(0) % SHARDS))[r];
            n = n < available ? n : available;
#endif
            for (uint32_t j = 0; j < n; ++j) {
                target[j] = origin + source[j];
            }
        }
        noc_async_read_barrier();
    }
}

// Publish every local candidate list to the other shards in this cluster.
// A shard's earliest 2048 winners suffice, including when all scores tie.
inline void merge(uint32_t id, uint32_t first, uint32_t nr, uint32_t local) {
    const auto start = id - id % SHARDS;
    const auto sem = get_semaphore(5);
    auto peer = [&](uint32_t j, uint32_t addr) {
        const auto xy = get_arg_val<uint32_t>(9 + start + j);
        return get_noc_addr(xy >> 16, xy & 65535, addr);
    };
#ifdef TRIM_MERGE
    const auto own = lengths(id % SHARDS);
    for (uint32_t j = 0; j < SHARDS; ++j) {
        if (j != id % SHARDS) {
            noc_async_write(own, peer(j, own), 32);
        }
    }
    noc_async_write_barrier();
#endif
    for (uint32_t j = 0; j < SHARDS; ++j) {
        noc_semaphore_inc(peer(j, sem), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(words(sem), SHARDS);
    noc_semaphore_set(words(sem), 0);
#ifdef TRIM_MERGE
    invalidate_l1_cache();
#endif
#ifdef SPLIT_MERGE
#ifdef NEMO_TEAM_REFINE
    if (refine::team::active(id, first, nr)) {
        auto gate = words(get_read_ptr(Q_RM) + refine::team::GATES);
        gate[0] = 0;
        gate[1] = 0;
        gate[2] = 0;
        asm volatile("fence" ::: "memory");
    }
#endif
    cb_reserve_back(MERGE_READY, 1);
    cb_push_back(MERGE_READY, 1);
#endif
    merge_rows(id, first, nr, local);
#ifdef SPLIT_MERGE
    cb_wait_front(MERGE_DONE, 1);
    invalidate_l1_cache();
#endif
}

inline void share(uint32_t id, uint32_t ids) {
    const uint32_t xy = get_arg_val<uint32_t>(SENDER_ARG);
    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(READY)), 1);
    noc_async_atomic_barrier();
    auto done = words(get_semaphore(DELIVERED));
    if constexpr (SPLIT == 2) {
        if (id % SHARDS >= QUERIES) {
            noc_semaphore_wait(done, 1);
            noc_semaphore_set(done, 0);
            return;
        }
    }
    // Three incoming blocks and one local read-complete notification.
    noc_semaphore_wait(done, 4);
    noc_semaphore_set(done, 0);
    if constexpr (SPLIT == 2) {
        const auto target = get_arg_val<uint32_t>(9 + id + QUERIES);
        constexpr auto bytes = GROUP * TOP * 4;
        noc_async_write(ids + bytes, get_noc_addr(target >> 16, target & 65535, ids), bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(target >> 16, target & 65535, get_semaphore(DELIVERED)), 1);
        noc_async_atomic_barrier();
    }
}

}  // namespace pf

void kernel_main() {
    using namespace pf;
    const auto id = get_arg_val<uint32_t>(0);
    const auto dst = TensorAccessor(ya, get_arg_val<uint32_t>(6), 2048);
    cb_wait_front(INFO, 1);
    invalidate_l1_cache();
    const auto start = words(get_read_ptr(INFO))[0];
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, start);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, start);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, start);
    const auto live = valid_rows(get_read_ptr(INFO));
#ifdef DYNAMIC_ROWS
#ifdef NEMO_COLD_SEGMENTS
    // All 512 physical keys pass through LayerNorm. Only live queries
    // execute QK and PV. Send the latter count in the high half.
    const auto n = cold::queries(id, words(get_read_ptr(INFO))[3 + cold::segment(id * 8)]);
    const auto message = live | (n << 16);
#else
    const auto message = live;
#endif
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, message);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, message);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, message);
#endif
#ifdef DENSE_GROUPS
    const bool dense = grouped_dense(start, live);
#ifdef DUAL_SENDER
    if (id < 2) {
#else
    if (id == 0) {
#endif
        const auto xy = get_arg_val<uint32_t>(SENDER_ARG);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(0)), dense ? 2 : 1);
        noc_async_atomic_barrier();
    }
#endif
    if constexpr (RANKS > 1 && !ALL_HEADS) {
        // A full launch below TOP has no IDs to exchange. One worker
        // releases the sender, preserving the on-chip cache barrier.
        if (!id && !exchange_needed(start, live)) {
            const auto xy = get_arg_val<uint32_t>(SENDER_ARG);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(READY)), WORKERS + 1);
            noc_async_atomic_barrier();
        }
    }
#ifdef SPLIT_KV
    cb_wait_front(TEMP, 1);
    invalidate_l1_cache();
#endif
    cb_reserve_back(SORT, 1);
    cb_reserve_back(CUTOFF, 1);
    cb_reserve_back(FLAT, 1);
    const auto flat = get_write_ptr(FLAT);
    if (live < TOKENS) {
        zero(flat, 2048);
        noc_async_read_barrier();
        for (uint32_t row = live + id; row < TOKENS; row += WORKERS) {
            noc_async_write(flat, dst.get_noc_addr(row), 2048);
        }
        noc_async_write_barrier();
    }
#ifdef DENSE_GROUPS
    if (dense) {
        const auto first = id * 8;
#ifdef NEMO_COLD_SEGMENTS
        if (n < 8) {
            zero(flat, 2048);
            noc_async_read_barrier();
            for (uint32_t r = n; r < 8; ++r) {
                noc_async_write(flat, dst.get_noc_addr(first + r), 2048);
            }
            noc_async_write_barrier();
        }
#else
        const auto n = rows(first, 8, live);
#endif
        if (n) {
            const auto begin = stamp();
#ifdef SPLIT_KV
            gather_half<1>(attention_count(start + first + n), 0, get_read_ptr(TEMP));
#endif
            cb_wait_front(OUT, 8);
            // The selector is idle, so use its L1 allocation to assemble
            // the eight local output rows in DRAM order.
            const auto result = get_write_ptr(SORT);
            for (uint32_t d = 0; d < 8; ++d) {
                for (uint32_t h = 0; h < 4 * n; ++h) {
                    const auto src = get_read_ptr(OUT) + d * 2048 + h / 16 * 1024 + h % 16 * 32;
                    const auto offset = result + h * 512 + d * 64;
                    noc_async_read(get_noc_addr(src), offset, 32);
                    noc_async_read(get_noc_addr(src + 512), offset + 32, 32);
                }
            }
            noc_async_read_barrier();
            cb_pop_front(OUT, 8);
            for (uint32_t r = 0; r < n; ++r) {
                noc_async_write(result + r * 2048, dst.get_noc_addr(first + r), 2048);
            }
            noc_async_write_barrier();
            if constexpr (profile) {
                auto timing = words(flat);
                timing[0] = id;
                timing[1] = n;
                timing[2] = timing[3] = timing[4] = 0;
                timing[5] = timing[6] = stamp() - begin;
                const auto debug = TensorAccessor(pa, get_arg_val<uint32_t>(8), 64);
                noc_async_write(flat, debug.get_noc_addr(first), 64);
                noc_async_write_barrier();
            }
        }
        return;
    }
#endif
    const auto rank = get_arg_val<uint32_t>(RANK_ARG);
    for (uint32_t epoch = 0; epoch < TOKENS; epoch += EPOCH) {
        const auto i = group_start(epoch, id);
        const auto nr = live_rows(i, id, live, rank);
        const auto s = scan(id, i + rank * QUERIES, start, live);
        const auto mine = s.mine;
        const auto owned = s.count;
        const bool sparse = owned && start + mine + owned > TOP;
        Counters perf;
        perf.entry = stamp();
        if (ALL_HEADS || exchange_needed(start, live) || sparse) {
            cb_reserve_back(IDS, ID_PAGES);
            const auto dst_id = get_write_ptr(IDS);
            if (sparse) {
                const auto lo = s.lo;
                const auto hi = s.hi;
                const auto local = ALL_HEADS ? dst_id : dst_id + rank * LOCAL_ROWS * TOP * 4;
#ifdef EARLY_DIRECT
                const bool direct = s.early;
#elif defined(NEMO_WIDE_DIRECT)
                const bool direct = start + mine + owned <= ROW_SIZE || split_direct(start + mine + owned, owned);
#elif defined(SHORT_DIRECT)
                const bool direct = start + mine + owned <= 32768;
#elif defined(DIRECT_MERGE)
                const bool direct = owned == 4 && start + mine + owned <= 32768;
#else
                constexpr bool direct = false;
#endif
                uint32_t dump_row = QUERIES;
#ifdef PROBE_INDEX
                dump_row = uint32_t(PROBE_INDEX) - mine;
#endif
                index(lo, start + mine - lo, hi - lo, owned, SHARDS > 1 ? dst_id : local, perf, direct, dump_row);
#ifdef DIRECT_MERGE
                if (direct) {
#ifdef SHORT_DIRECT
                    exchange_short(id, start + mine, owned, local);
#else
                    exchange_scores(id, start + mine, owned, local);
#endif
                }
#endif
                if (!direct && SHARDS > 1) {
                    merge(id, start + mine, owned, local);
#ifdef OWN_QUERIES
                    release_winners(id);
#endif
                }
#if defined(CANONICAL_ORDER) && !(defined(ORDERED_BITS) && defined(SPLIT_MERGE))
                chronological(id, start + mine, owned, local);
#endif
            }
            if constexpr (RANKS > 1 && !ALL_HEADS) {
                share(id, dst_id);
            }
            if (const auto trace = get_arg_val<uint32_t>(7)) {
                const auto debug = TensorAccessor(pa, trace, TOP * 4);
                for (uint32_t r = 0; r < nr; ++r) {
                    if (start + query_row(i, id, r, rank) >= TOP) {
                        noc_async_write(dst_id + r * TOP * 4, debug.get_noc_addr(query_row(i, id, r, rank)), TOP * 4);
                    }
                }
                noc_async_write_barrier();
            }
            cb_push_back(IDS, ID_PAGES);
        }
        perf.index = stamp();
#ifdef SHORT_TIMING
        uint32_t gathered = 0, available = 0;
#endif
        for (uint32_t r = 0; r < nr; ++r) {
            // Once OUT is ready, every selected ID for this query has
            // been consumed. Its slot now holds the sixteen output heads.
#ifdef SPLIT_KV
            gather_half<1>(start + query_row(i, id, r, rank) + 1, get_write_ptr(IDS) + r * TOP * 4, get_read_ptr(TEMP));
#endif
            const auto result = ALL_HEADS ? heads(get_write_ptr(IDS), r, 0) : flat;
#ifdef SHORT_TIMING
            gathered = stamp();
#endif
            cb_wait_front(OUT, 8);
#ifdef SHORT_TIMING
            available = stamp();
#endif
            for (uint32_t d = 0; d < 8; ++d) {
                for (uint32_t h = 0; h < HEADS; ++h) {
                    const auto src = get_read_ptr(OUT) + d * 2048 + h * 32;
                    const auto offset = result + h * 512 + d * 64;
                    noc_async_read(get_noc_addr(src), offset, 32);
                    noc_async_read(get_noc_addr(src + 512), offset + 32, 32);
                }
            }
            noc_async_read_barrier();
            cb_pop_front(OUT, 8);
            noc_async_write(result + (ALL_HEADS ? rank * 2048 : 0), dst.get_noc_addr(query_row(i, id, r, rank)), 2048);
            noc_async_write_barrier();
        }
#if defined(SCAN_PROFILE) || defined(SHORT_TIMING)
        const auto return_start = stamp();
#endif
#ifdef OWN_QUERIES
        return_heads(id, rank, live, nr, get_write_ptr(IDS), dst);
#endif
        if constexpr (profile) {
            perf.attention = stamp();
            const auto debug = TensorAccessor(pa, get_arg_val<uint32_t>(8), 64);
#ifdef SCAN_EVENTS
            if (sparse && !s.early) {
                // Shards 4 and 5 have no QK/PV rows. Include them here
                // because they still participate in every cutoff.
                invalidate_l1_cache();
                const auto buffer = get_read_ptr(INFO) + SCAN_EVENTS;
                auto events = words(buffer);
                events[20] = id + 1;
                events[21] = perf.gather + perf.selection;
                events[22] = perf.selection;
                events[23] = perf.index - perf.entry;
                for (uint32_t j = 0; j < 4; ++j) {
                    noc_async_write(buffer + 64 * j, debug.get_noc_addr(TOKENS + 4 * id + j), 64);
                }
#ifdef NEMO_DIRECT_RANK
                if (handoff_active() && refine::team::active(id, start + mine, owned)) {
                    noc_async_write(
                        get_read_ptr(INFO) + terminal_rank::PROFILE, debug.get_noc_addr(query_row(i, id, 1, rank)), 64);
                }
#endif
                noc_async_write_barrier();
            }
#endif
            if (!nr) {
                continue;
            }
            auto timing = words(flat);
            timing[0] = id;
            timing[1] = nr;
            timing[2] = perf.gather;
            timing[3] = perf.selection;
            timing[4] = perf.index - perf.entry - perf.gather - perf.selection;
            timing[5] = perf.attention - perf.index;
            timing[6] = perf.attention - perf.entry;
#ifdef SCAN_PROFILE
            invalidate_l1_cache();
#ifdef DETACH_AT
            // The low range is still the worker ID. Mark direct tails
            // in the second range for the per-owner timing diagnostic.
            timing[0] += WORKERS * words(get_read_ptr(INFO) + BUSY_FLAGS)[2];
#endif
            for (uint32_t j = 0; j < 8; ++j) {
#ifdef SHORT_SCAN
                const bool recorded = sparse && split_scores(start + mine + owned, owned);
#else
                const bool recorded = sparse && !s.early;
#endif
                timing[7 + j] = recorded ? words(get_read_ptr(INFO) + 1024)[j] : 0;
            }
            timing[15] = perf.attention - return_start;
#elif defined(SHORT_TIMING)
            timing[7] = gathered - perf.index;
            timing[8] = available - gathered;
            timing[9] = return_start - available;
            timing[10] = perf.attention - return_start;
#if defined(SPLIT_KV) && !defined(BFP8_CACHE)
            for (uint32_t j = 0; j < 5; ++j) {
                timing[11 + j] = words(get_read_ptr(INFO) + 256)[j];
            }
#endif
#endif
            noc_async_write(flat, debug.get_noc_addr(query_row(i, id, 0, rank)), 64);
            noc_async_write_barrier();
        }
    }
}
