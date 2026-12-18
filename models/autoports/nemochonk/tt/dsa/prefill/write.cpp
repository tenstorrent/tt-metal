// SPDX-License-Identifier: Apache-2.0
#include "selection.hpp"
#ifdef SHARED_CUTOFF
#include "cutoff.hpp"
#endif
#ifdef REFINE_INDEX
#include "refine.hpp"
#endif
#ifdef OWN_QUERIES
#include "owner.hpp"
#endif
#include "ckernel.h"
#include "ckernel_defs.h"

namespace pf {
#ifdef DIRECT_MERGE
// Two rows per worker at four queries, two context shards. Interleave
// query 0 with 2 and 1 with 3. In each pair, the locally owned row
// starts at its final offset and its partner occupies the outgoing slot.
// The lower shard is rounded upwards so both halves fit in either slot.
static_assert(ALL_HEADS && SHARDS == 2 && QUERIES == 4 && TOKENS == EPOCH);
inline uint32_t row_base(uint32_t i) { return i % 2 ? get_write_ptr(CUTOFF) + 128 * 1024 : get_write_ptr(SORT); }

inline void exchange_scores(uint32_t id, uint32_t first, uint32_t local) {
    const auto mid = boundary(first + 4, 1);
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
    const auto remote_hist = local + 2 * TOP * 4;
    // The peer's temporary buffer and upper ID slots stay idle throughout
    // score ingestion. Only receive once its complete row is available.
    noc_async_write(hist + theirs * 8192, peer(remote_hist), 16384);
    for (uint32_t i = 0; i < 2; ++i) {
        const auto outgoing = row_base(i) + (id % 2 ? 0 : mid * 4);
        noc_async_write(outgoing, peer(tmp), mid * 4);
        noc_async_write_barrier();
        sync(1 + 2 * i);
        noc_async_read(get_noc_addr(tmp), outgoing, mid * 4);
        auto local_counts = words(hist + (mine + i) * 8192);
        auto counts = words(remote_hist + i * 8192);
        invalidate_l1_cache();
        for (uint32_t j = 0; j < 2048; ++j) {
            counts[j] = counts[j] + local_counts[j];
        }
        noc_async_read_barrier();
        if (i == 0) {
            sync(2);
        }
    }
    invalidate_l1_cache();
    // Both merged rows are contiguous. Select straight into their output
    // slots, leaving 128 KiB for candidates, even in the all-tie case.
    for (uint32_t i = 0; i < 2; ++i) {
        select<true>(row_base(i), local + i * TOP * 4, hist, first + mine + i + 1, 0, remote_hist + i * 8192, true);
    }
}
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
            return row_base(r) + (r / 2) * boundary(origin + first + nr, 1) * 4;
        }
#endif
        return r < half ? data + bytes * r : hist + 64 * 4096 - (QUERIES - r) * bytes;
    };
    // Compact selection only needs the first histogram. For eight
    // simultaneous rows its unused neighbours hold temporary positions.
    if constexpr (QUERIES == 8) {
        positions = hist + 8192;
    }
    const auto scratch = hist + (SPLIT_INDEX_ROWS ? 5 : QUERIES + (QUERIES == 8)) * 8192;
    uint32_t sizes[QUERIES] = {};
#ifdef PRUNE_INDEX
    if (!direct) {
        // Retain explicit positions for the survivors. Once a row fills and
        // is reduced, the smallest retained key bounds all future cutoffs.
        // Equal later keys also lose because the order is chronological.
        uint32_t threshold[QUERIES] = {};
        const auto begin = stamp();
        const auto previous = perf.selection;
        for (uint32_t k = 0; k < end; k += 32) {
            cb_wait_front(LOGITS, 1);
            invalidate_l1_cache();
            for (uint32_t r = 0; r < nr && (!SPLIT_INDEX_ROWS || r < 4); ++r) {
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
                    perf);
            }
#ifdef PROBE_INDEX
            probe(origin, k, dump_row);
#endif
            cb_pop_front(LOGITS, 1);
#ifdef SHARED_CUTOFF
            share_cutoff<0>(get_arg_val<uint32_t>(0), k + 32, origin + first + nr, nr, sizes, threshold);
#endif
        }
        if constexpr (SPLIT_INDEX_ROWS) {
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
        for (uint32_t base = 0; base < end;) {
            const auto begin = stamp();
            for (uint32_t r = 0; r < nr; ++r) {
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
            for (uint32_t k = base; k < high; k += 32) {
                cb_wait_front(LOGITS, 1);
                invalidate_l1_cache();
                const auto scores = words(get_read_ptr(LOGITS));
                for (uint32_t r = 0; r < nr; ++r) {
                    const auto limit = first + r + 1;
                    const auto n = k >= limit ? 0 : (k + 32 <= limit ? 32 : limit - k);
                    auto dest = words(row_addr(r) + sizes[r] * 4);
                    const auto counts = hist + 8192 * r;
                    if (PACKED_KEYS && n == 32) {
                        for (uint32_t row = 0; row < 4; ++row) {
                            // Read the four chronological groups of eight banks.
#pragma GCC unroll 8
                            for (uint32_t bank = 0; bank < 8; ++bank) {
                                const auto x = (bank / 4) * 256 + r * 16 + (bank % 4) * 4 + row;
                                const auto key = ordered(scores[x]);
                                add(counts, key);
                                dest[row * 8 + bank] = key;
                            }
                        }
                    } else {
                        for (uint32_t j = 0; j < n; ++j) {
                            const auto c = PACKED_KEYS && k + 32 <= end ? (j % 8) * 4 + j / 8 : j;
                            const auto key = ordered(scores[(c / 16) * 256 + r * 16 + c % 16]);
                            add(counts, key);
                            dest[j] = key;
                        }
                    }
                    sizes[r] += n;
                }

#ifdef PROBE_INDEX
                probe(origin, k, dump_row);
#endif
                cb_pop_front(LOGITS, 1);
            }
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
    constexpr uint32_t page = TOP * 4;
    const auto start = id - id % SHARDS;
    const auto end = first + nr;
    const auto storage = get_write_ptr(SORT);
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
    // The global fabric barrier after this merge protects every list from
    // being reused by softmax until its last remote read has completed.
    const auto scores = get_write_ptr(CUTOFF);
    const auto ids = scores + page * SHARDS;
    const auto hist = ids + page * SHARDS;
    const auto scratch = hist + 8192;
    static_assert((3 * SHARDS + 2) * page + 8192 <= 64 * 4096);
    for (uint32_t i = 0; i < LOCAL_ROWS; ++i) {
        const auto r = (id % SHARDS) * LOCAL_ROWS + i;
        if (r >= nr || first + r < TOP) {
            continue;
        }
        uint32_t count = 0;
        for (uint32_t j = 0; j < SHARDS; ++j) {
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
        clear(hist);
        for (uint32_t k = 0; k < count; ++k) {
            add(hist, words(scores)[k]);
        }
#ifdef REFINE_INDEX
        if (first + r >= 262144) {
            // Keep the lists intact while locating the provisional cutoff.
            select<true>(scores, local + page * i, scratch, count, 0, hist, true);
            refine::cutoff(r, scores, ids, count, local + page * i);
            clear(hist);
            for (uint32_t k = 0; k < count; ++k) {
                add(hist, words(scores)[k]);
            }
        }
#endif
        select(scores, local + page * i, scratch, count, 0, hist, true, ids);
    }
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
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, live);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, live);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, live);
#endif
#ifdef DENSE_GROUPS
    const bool dense = grouped_dense(start, live);
    if (id == 0) {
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
        const auto n = rows(first, 8, live);
        if (n) {
            const auto begin = stamp();
#ifdef SPLIT_KV
            gather_half<1>(start + first + n, 0, get_read_ptr(TEMP));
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
        const auto mine = i + rank * QUERIES;
        const auto owned = rows(mine, QUERIES, live);
        const bool sparse = owned && start + mine + owned > TOP;
        Counters perf;
        perf.entry = stamp();
        if (ALL_HEADS || exchange_needed(start, live) || sparse) {
            cb_reserve_back(IDS, ID_PAGES);
            const auto dst_id = get_write_ptr(IDS);
            if (sparse) {
                const auto end = start + mine + owned;
                const auto lo = boundary(end, id % SHARDS);
                const auto hi = boundary(end, id % SHARDS + 1);
                const auto local = ALL_HEADS ? dst_id : dst_id + rank * LOCAL_ROWS * TOP * 4;
#ifdef DIRECT_MERGE
                const bool direct = owned == 4 && end <= 32768;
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
                    exchange_scores(id, start + mine, local);
                }
#endif
                if (!direct && SHARDS > 1) {
                    merge(id, start + mine, owned, local);
#ifdef OWN_QUERIES
                    release_winners(id);
#endif
                }
#ifdef CANONICAL_ORDER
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
        for (uint32_t r = 0; r < nr; ++r) {
            // Once OUT is ready, every selected ID for this query has
            // been consumed. Its slot now holds the sixteen output heads.
#ifdef SPLIT_KV
            gather_half<1>(start + query_row(i, id, r, rank) + 1, get_write_ptr(IDS) + r * TOP * 4, get_read_ptr(TEMP));
#endif
            const auto result = ALL_HEADS ? heads(get_write_ptr(IDS), r, 0) : flat;
            cb_wait_front(OUT, 8);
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
#ifdef OWN_QUERIES
        return_heads(id, rank, live, nr, get_write_ptr(IDS), dst);
#endif
        if constexpr (profile) {
            if (!nr) {
                continue;
            }
            perf.attention = stamp();
            const auto debug = TensorAccessor(pa, get_arg_val<uint32_t>(8), 64);
            auto timing = words(flat);
            timing[0] = id;
            timing[1] = nr;
            timing[2] = perf.gather;
            timing[3] = perf.selection;
            timing[4] = perf.index - perf.entry - perf.gather - perf.selection;
            timing[5] = perf.attention - perf.index;
            timing[6] = perf.attention - perf.entry;
            noc_async_write(flat, debug.get_noc_addr(query_row(i, id, 0, rank)), 64);
            noc_async_write_barrier();
        }
    }
}
