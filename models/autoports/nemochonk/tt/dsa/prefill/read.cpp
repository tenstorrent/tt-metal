// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"
#ifdef RING_PAIRS
#include "ring.hpp"
#ifdef RELAY_RING
#include "relay.hpp"
#ifdef NEMO_CHAIN_RELAY
#include "chain.hpp"
#endif
#ifdef NEMO_SPARSE_TABLE
#include "sparse_table.hpp"
#endif
#endif
#endif
#ifdef STRIPED_TAIL
#include "striped_reader.hpp"
#endif
#include "../index_cache.hpp"
#if defined(SPLIT_INDEX) || defined(SPLIT_DIRECT)
#include "selection.hpp"
#ifdef NEMO_FOUR_CONSUME
#include "four_consume.hpp"
#endif
#ifdef PARALLEL_SELECT
#include "parallel_select.hpp"
#endif
#ifdef SPLIT_MERGE
#include "merge.hpp"
#endif
#ifdef SHARED_CUTOFF
#include "cutoff.hpp"
#ifdef SAMPLE_THRESHOLD
#include "pilot.hpp"
#ifdef NEMO_PILOT_POOL
#include "pilot_pool.hpp"
#endif
#endif
#endif
#endif
#ifdef MASK_PAIRS
#include "mask_pairs.hpp"
#ifdef NEMO_SCORE_AHEAD
#include "score_ahead.hpp"
#endif
#endif
#ifdef NEMO_RESIDENT_FOUR
#define NEMO_RESIDENT_INPUT
#include "resident_four_io.hpp"
#endif
#include "../cache_io.hpp"
#include "norm_input.hpp"

namespace pf {
inline void cache_barrier(uint32_t id, uint32_t phase = 1) {
    auto signal = [](uint32_t i, uint32_t sem) {
        const auto xy = get_arg_val<uint32_t>(9 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(sem)), 1);
    };
    signal(0, 0);
    noc_async_atomic_barrier();
    if (id == 0) {
        noc_semaphore_wait(words(get_semaphore(0)), WORKERS * phase);
        for (uint32_t i = 1; i < WORKERS; ++i) {
            signal(i, 1);
        }
        noc_async_atomic_barrier();
    } else {
        noc_semaphore_wait(words(get_semaphore(1)), phase);
    }
}
}  // namespace pf

void kernel_main() {
    using namespace pf;
    constexpr uint32_t block = get_compile_time_arg_val(5);
    const uint32_t id = get_arg_val<uint32_t>(0);
    const auto x = TensorAccessor(xa, get_arg_val<uint32_t>(1), 4608);
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(2), POS_BYTES);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(3), TABLE_BYTES);
#ifdef NEMO_KV_PHASE
    const auto kv = packed_kv::BankOrder{TensorAccessor(ka, get_arg_val<uint32_t>(4), packed_kv::bytes)};
#else
    const auto kv = TensorAccessor(ka, get_arg_val<uint32_t>(4), packed_kv::bytes);
#endif
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(5), 256);

#ifdef BFP8_CACHE
    cb_reserve_back(48, 1);
#endif
    cb_reserve_back(INFO, 1);
    cb_reserve_back(TEMP, 1);
    cb_reserve_back(ONES, 1);
    const auto tmp = get_write_ptr(TEMP);
    const auto pt = tmp + 8192;
    noc_async_read(pos.get_noc_addr(0), get_write_ptr(INFO), POS_BYTES);
    zero(get_write_ptr(ONES), 2048);
    noc_async_read_barrier();
    invalidate_l1_cache();
    // The metadata describes the complete outer launch. Only this
    // worker's private copy is adjusted for a successive scratch window.
    auto meta = words(get_write_ptr(INFO));
    const uint32_t row_offset = get_arg_val<uint32_t>(SENDER_ARG + 1);
    const uint32_t start = meta[0] + row_offset;
    meta[0] = start;
#ifdef DYNAMIC_ROWS
    const uint32_t count = meta[2];
    meta[2] = count > row_offset ? count - row_offset : 0;
#endif
#ifdef DETACH_AT
    auto busy = words(get_write_ptr(INFO) + BUSY_FLAGS);
    busy[0] = 0;
    busy[1] = 0;
    busy[2] = 0;
#endif
#ifdef SCAN_EVENTS
    auto events = words(get_write_ptr(INFO) + SCAN_EVENTS);
    for (uint32_t j = 0; j < 64; ++j) {
        events[j] = 0;
    }
#endif
    const auto live = valid_rows(get_write_ptr(INFO));
    cb_push_back(INFO, 1);
    const uint32_t needed = live ? (((start + live - 1) / block + 1) * 4 + 63) & ~63u : 0;
#if defined(SCAN_EVENTS) && defined(RELAY_RING)
    const auto table_start = stamp();
#endif
    if (needed) {
        bool full_table = true;
#ifdef NEMO_SPARSE_TABLE
        // Shared IK tiles overwrite the initial page table.
        // The loader still holds a complete table for the original
        // ring::restore before ranking, refinement and KV gathering.
        const auto ranges = sparse_table::initial(id, get_arg_val<uint32_t>(RANK_ARG), start, live, block, TABLE_BYTES);
        if (ranges.count) {
            const auto base = table.get_noc_addr(0);
            for (uint32_t j = 0; j < ranges.count; ++j) {
                const auto span = ranges.spans[j];
                noc_async_read(base + span.first, pt + span.first, span.last - span.first);
            }
            full_table = false;
        }
#endif
        if (full_table) {
            noc_async_read(table.get_noc_addr(0), pt, needed < TABLE_BYTES ? needed : TABLE_BYTES);
        }
    }
    for (uint32_t f = 0; f < 4; ++f) {
        for (uint32_t c = 0; c < 8; ++c) {
            words(get_write_ptr(ONES))[f * 128 + c] = 0x3f803f80;
        }
    }
    cb_push_back(ONES, 1);
    noc_async_read_barrier();
    invalidate_l1_cache();
#if defined(SCAN_EVENTS) && defined(RELAY_RING)
    const auto table_done = stamp();
#endif
#ifdef RING_PAIRS
    uint32_t suffix_begin = ~0u;
#endif
    auto slot = [&](uint32_t i) {
#ifdef RING_PAIRS
        if (i >= suffix_begin) {
            return ring::suffix()[i / block - suffix_begin / block] * block + i % block;
        }
#endif
        return words(pt)[i / block] * block + i % block;
    };

    if constexpr (KEY_NORM) {
        const auto params = TensorAccessor(xa, get_arg_val<uint32_t>(9 + WORKERS), 6144);
        index_norm::load<24, 1>(params, 2);
    }

    auto store_key = [&](uint32_t slot, uint32_t src) {
#ifdef TILED_INDEX_CACHE
        index_cache::store(ik, slot, src, tmp + 1280);
#else
        noc_async_write(src, ik.get_noc_addr(slot), 256);
#endif
    };
    // Populate only this chunk's physical slots. Every subsequent read is
    // bounded by the query's absolute position, including the indexer.
    for (uint32_t i = id; i < live; i += WORKERS) {
        const auto src = x.get_noc_addr(i);
#ifdef NEMO_COLD_SEGMENTS
        const bool active = cold::position(i) < meta[3 + cold::segment(i)];
#else
        constexpr bool active = true;
#endif
        const auto dst = active ? slot(start + i) : 0;
        noc_async_read(src + 2048, tmp, 1024);
        noc_async_read(src + 4224, tmp + 1024, 256);
        noc_async_read_barrier();
#ifdef BFP8_CACHE
        packed_kv::store(kv, dst, tmp);
#else
        if (active) {
            noc_async_write(tmp, kv.get_noc_addr(dst), 1024);
        }
#endif
        if constexpr (KEY_NORM) {
            cb_reserve_back(27, 1);
            for (uint32_t offset = 0; offset < 2048; offset += 256) {
                noc_async_read(get_noc_addr(tmp + 1024), get_write_ptr(27) + offset, 256);
            }
            noc_async_read_barrier();
            cb_push_back(27, 1);
            cb_wait_front(32, 1);
            if (active) {
#ifdef NEMO_RECORD_KEYS
                // Independently address the linear projection and the paged cache.
                const auto record = TensorAccessor(ia, NEMO_RECORD_KEYS, 256);
                noc_async_write(get_read_ptr(32), record.get_noc_addr(i), 256);
#endif
                store_key(dst, get_read_ptr(32));
            }
            noc_async_write_barrier();
            cb_pop_front(32, 1);
        } else {
            if (active) {
                store_key(dst, tmp + 1024);
            }
            noc_async_write_barrier();
        }
    }
#ifdef LOCAL_KV
    if (live) {
        const auto end = start + live;
#ifdef NEMO_DENSE_PAGES
        if (grouped_dense(start, live)) {
            // One 32-token page per source, in [K|V] row order. All
            // current-window reads bypass the concurrent cache writes.
            const auto first = dense_page::page(id) * 32;
            if (first < end) {
                const auto n = rows(first, 32, end);
                cb_reserve_back(dense_page::raw, 16);
                const auto dst = get_write_ptr(dense_page::raw);
                for (uint32_t j = 0; j < n; ++j) {
                    const auto row = first + j;
                    const auto src = row < start ? kv.get_noc_addr(slot(row)) : x.get_noc_addr(row - start) + 2048;
                    noc_async_read(src, dst + j * 1024, 1024);
                }
                zero(dst + n * 1024, (32 - n) * 1024);
                noc_async_read_barrier();
                cb_push_back(dense_page::raw, 16);
                // Keep the packed output immutable for the entire program.
                cb_wait_front(IK, 16);
            }
        } else
#endif
        {
            const auto skip = skip_rows(end);
            // The current window is still in flight on other workers.
            // Read its K,V directly from the projections. The same bytes
            // are stored into the BF16 cache above without conversion.
#ifdef NEMO_HELD_KV
            const auto bound = end < RESIDENT_PREFIX ? end : RESIDENT_PREFIX;
#ifdef NEMO_CARRY_KV
            // A preceding grouped dense window populated the tiled page
            // buffers instead of CB58. Refill on the first sparse window.
            const auto first = start <= TOP ? 0u : (start < RESIDENT_PREFIX ? start : RESIDENT_PREFIX);
#else
            constexpr auto first = 0u;
#endif
            const auto stripe = (first + WORKERS - 1 - id) / WORKERS;
            auto prefix = get_write_ptr(KV_PREFIX) + stripe * 1024;
            for (uint32_t row = id + stripe * WORKERS; row < bound; row += WORKERS) {
                const auto src = row < start ? kv.get_noc_addr(slot(row)) : x.get_noc_addr(row - start) + 2048;
                noc_async_read(src, prefix, 1024);
                prefix += 1024;
            }
            constexpr auto suffix = RESIDENT_PREFIX;
#else
            constexpr auto suffix = 0u;
#endif
            auto target = get_write_ptr(KV_ROWS);
            for (uint32_t flat = suffix + id; flat < end - skip; flat += WORKERS) {
                const auto row = staged_token(flat, skip);
                const auto src = row < start ? kv.get_noc_addr(slot(row)) : x.get_noc_addr(row - start) + 2048;
                noc_async_read(src, target, 1024);
                target += 1024;
            }
            noc_async_read_barrier();
        }
    }
#endif
#ifdef LOCAL_INDEX
    const auto history = shared_pages(start, live);
    const auto index_scratch = get_read_ptr(CUTOFF);
    for (uint32_t stripe = 0; stripe * LANES < history; ++stripe) {
        const auto page = index_page(id, stripe);
        if (page < history) {
            const auto bank = (id % SLICES) * (8 / SLICES);
            const auto physical = slot(page * 32) + bank;
            const auto target = index_scratch + index_slot(page);
            for (uint32_t j = 0; j < 8 / SLICES; ++j) {
                noc_async_read(ik.get_noc_addr(physical + j), target + j * 1024, 1024);
            }
        }
    }
    noc_async_read_barrier();
#endif
    cache_barrier(id);
#ifdef NEMO_SPARE_KV
    if (id < spare_kv::peers && live && spare_kv::active(skip_rows(start + live))) {
        const auto xy = get_arg_val<uint32_t>(SENDER_ARG + 2);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(spare_kv::ready)), 1);
        noc_async_atomic_barrier();
    }
#endif
#if defined(SCAN_EVENTS) && defined(RELAY_RING)
    const auto setup_done = stamp();
#endif
#ifdef EXPAND_COMPACT
    // An ordinary unpack of each pair preserves the hardware's BFP8_B
    // conversion. All workers publish an equal number of eight-tile groups.
    const auto steps = expand_steps(start, live);
    if (steps) {
        for (uint32_t group = 0; group < steps; ++group) {
            cb_reserve_back(47, EXPAND_TILES);
            const auto target = get_write_ptr(47);
            for (uint32_t j = 0; j < EXPAND_TILES; ++j) {
                const auto row = 2 * (id + WORKERS * (group * EXPAND_TILES + j));
                const auto dest = target + j * packed_kv::bytes;
                if (row < start + live) {
                    noc_async_read(kv.get_noc_addr(slot(row) / 2), dest, packed_kv::bytes);
                } else {
                    zero(dest, packed_kv::bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(47, EXPAND_TILES);
        }
        // The packer publishes an initial gap plus one group per input.
        // These slots are never written again in this invocation.
        for (uint32_t group = 0; group <= steps; ++group) {
            cb_wait_front(EXPANDED, EXPAND_TILES);
            cb_pop_front(EXPANDED, EXPAND_TILES);
        }
        cache_barrier(id, 2);
    }
#endif
#ifdef RESIDENT_COMPACT
    // Staging includes the current K/V pages, so it follows the
    // cache-write barrier even when a page holds a partial pair.
#ifdef EXPAND_COMPACT
    if (!steps && live && start + live <= 32768) {
#else
    if (live && start + live <= 32768) {
#endif
        const auto pairs = (start + live + 1) / 2;
        const auto skipped = resident::skip(pairs);
        auto target = pt + resident::offset;
        for (uint32_t flat = id; flat < pairs - skipped; flat += WORKERS) {
            const auto row = 2 * resident::position(flat, skipped);
            noc_async_read(kv.get_noc_addr(slot(row) / 2), target, resident::pair_bytes);
            target += resident::pair_bytes;
        }
        noc_async_read_barrier();
        cache_barrier(id, 2);
    }
#endif
#ifdef SPLIT_KV
    cb_push_back(TEMP, 1);
#endif
    const auto rank = get_arg_val<uint32_t>(RANK_ARG);
    for (uint32_t epoch = 0; epoch < TOKENS; epoch += EPOCH) {
        const auto first = group_start(epoch, id);
        const auto s = scan(id, first + rank * QUERIES, start, live);
        const auto i = s.mine;
        const auto nr = s.count;
        const auto end = start + i + nr;
        const bool dense = grouped_dense(start, live);
#ifdef NEMO_COLD_SEGMENTS
        const uint32_t packed = cold::queries(id, meta[3 + cold::segment(id * 8)]);
#else
        const uint32_t packed = rows(id * 8, 8, live);
#endif
        const bool sparse = !dense && (ALL_HEADS || exchange_needed(start, live) || (nr && end > TOP));
        if (nr && end > TOP) {
            cb_reserve_back(IQ_RM, 4);
            cb_reserve_back(WEIGHTS, 1);
            zero(get_write_ptr(IQ_RM), 8192);
            zero(get_write_ptr(WEIGHTS), 2048);
            for (uint32_t r = 0; r < nr; ++r) {
                noc_async_read(x.get_noc_addr(i + r) + 4480, tmp + r * 64, 64);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            for (uint32_t r = 0; r < nr; ++r) {
                for (uint32_t h = 0; h < 4; ++h) {
                    const auto row = h * PITCH + r;
                    noc_async_read(x.get_noc_addr(i + r) + 3072 + h * 256, get_write_ptr(IQ_RM) + row * 256, 256);
                    const uint32_t mix = (words(tmp + 64 * r)[h / 2] >> (16 * (h % 2))) & 65535;
                    const uint32_t pair = (mix << 16) | mix;
                    auto p = words(get_write_ptr(WEIGHTS));
                    for (uint32_t c = 0; c < 8; ++c) {
                        p[mix_offset(row) + c] = pair;
                        p[128 + mix_offset(row) + c] = pair;
                    }
                }
            }
            noc_async_read_barrier();
            cb_push_back(IQ_RM, 4);
            cb_push_back(WEIGHTS, 1);
            const auto lo = s.lo;
            const auto hi = s.hi;
#ifdef MULTICAST_INDEX
#ifdef DETACH_AT
            bool detached = false;
#endif
            const auto stream = shared_stream(start, live, id % SHARDS);
            [[maybe_unused]] const auto begin_shared = stream.lo;
            [[maybe_unused]] const auto end_shared = stream.hi;
            const auto loader = get_arg_val<uint32_t>(SENDER_ARG + 2);
            auto credit = [&](uint32_t sem) {
                noc_semaphore_inc(get_noc_addr(loader >> 16, loader & 65535, get_semaphore(sem)), 1);
                noc_async_atomic_barrier();
            };
#ifdef STRIPED_TAIL
            const bool striped = id % SHARDS == SHARDS - 1;
            const auto shared_pages = stream.size() / 32;
            if (striped && shared_pages) {
                stripe::enter(shared_pages);
            }
#else
            constexpr bool striped = false;
#endif
#ifdef RING_PAIRS
            // Register only AFTER the private prefix. Until then both
            // the pilot and direct scan can still read the page table.
            const bool ring_active = !striped && stream.size();
#else
            // Cache insertion and its normalization alias are now drained.
            if (!striped && stream.size()) {
                credit(registered(other_stream(id)));
            }
#endif
#if !defined(CONSUME_MULTICAST) && !defined(FLOW_RING)
            [[maybe_unused]] auto copy_shared = [&](uint32_t delta, uint32_t dst) {
#ifdef STRIPED_TAIL
                if (striped) {
                    stripe::fetch(delta / 32, dst);
                    return;
                }
#endif
                const auto pair = delta / 64;
                if (!(delta & 32u)) {
                    noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), pair + 1);
                }
                // A shared IQ allocation occupies the first 8 KiB in
                // three-slot mode and is separate with four.
                const auto addr = get_read_ptr(SUMS) + pair_offset(pair % PAIRS) + ((delta & 32u) ? 8192 : 0);
                noc_async_read(get_noc_addr(addr), dst, 8192);
            };
#endif
#endif
#ifdef SPLIT_INDEX
            static_assert(QUERIES == 8 && CHUNK == 6144 && TOKENS <= EPOCH);
            uint32_t sizes[4] = {}, threshold[4] = {};
            Counters counters;
#ifdef ALIGN_CUTOFF
#ifdef DEFER_TAIL
            DeferredBound pending;
#endif
            const auto lag = cutoff_lag(id, rank, end, nr);
#endif
#ifdef SCAN_PROFILE
            // INFO beyond the page/position metadata and shortlist lengths
            // remains live until the end of the single owned-query epoch.
            uint32_t reserve = 0, issue = 0, barrier = 0, stall = 0, consume_time = 0, cutoff = 0;
            auto profile_data = words(get_read_ptr(INFO) + 1024);
            profile_data[6] = profile_data[7] = 0;
#ifdef SCAN_EVENTS
            const auto entered = stamp();
            auto snapshot = [&](uint32_t at) {
                events[at] = reserve;
                events[at + 1] = issue;
                events[at + 2] = barrier;
                events[at + 3] = stall;
                events[at + 4] = consume_time;
                events[at + 5] = cutoff;
            };
#endif
#endif
            // The upper four rows use the second 64 KiB of selector scratch.
            const auto ingest = [&](uint32_t k) {
#ifdef SCAN_PROFILE
                const auto before = stamp();
#endif
                cb_wait_front(SECOND_LOGITS, 1);
#if defined(RING_PAIRS) && !defined(RELAY_RING)
                if (ring_active && begin_shared <= k && k < end_shared) {
                    ring::retire(k - begin_shared, stream.size(), credit);
                }
#endif
#ifdef CONSUME_MULTICAST
                // The second score page proves both input pages have left
                // TRISC. The two-page lookahead leaves three slots in flight.
                if (release_pair(k, begin_shared, end_shared)) {
                    const auto slot = ((k - begin_shared) / 64) % PAIRS;
                    credit(credit_base(other_stream(id)) + slot);
                }
#endif
#ifdef SCAN_PROFILE
                const auto ready = stamp();
                stall += ready - before;
#endif
                invalidate_l1_cache();
                const auto hist = get_read_ptr(CUTOFF) + 65536;
#ifdef KEY_MASKS
                const bool by_key = key_filter::enabled(end, nr) && k + 32 < hi && k + 32 <= start + i + 5;
#else
                constexpr bool by_key = false;
#endif
#ifdef SCREEN_ROWS
                const auto wanted =
#ifdef ALIGN_CUTOFF
                    defer_tile<1>(k - lo, lag, get_read_ptr(SECOND_LOGITS)) ? 0u :
#endif
                    !by_key && k + 32 < hi && k + 32 <= start + i + 5
                        ? screen<4>(get_read_ptr(SECOND_LOGITS), threshold)
                        : ~0u;
#endif
                for (uint32_t j = 0; j + 4 < nr; ++j) {
#ifdef SCREEN_ROWS
                    const auto bands = candidates<4, SECOND_LOGITS>(wanted, j, by_key);
                    if (!bands) {
                        continue;
                    }
#else
                    constexpr auto bands = ~0u;
#endif
                    const auto keys = hist + 65536 + j * 32768;
                    const auto out = hist + (j + 1) * 8192;
                    consume(
                        j + 4,
                        k - lo,
                        start + i - lo,
                        hi - lo,
                        keys,
                        out,
                        hist,
                        hist + 40960,
                        get_read_ptr(SECOND_LOGITS),
                        sizes[j],
                        threshold[j],
                        counters,
                        bands,
                        by_key);
                }
                cb_pop_front(SECOND_LOGITS, 1);
#ifdef SCAN_PROFILE
                const auto after = stamp();
                consume_time += after - ready;
#endif
#ifdef ALIGN_CUTOFF
#ifdef DEFER_TAIL
                share_cutoff<1>(id, k - lo + 32, end, nr, sizes, threshold, &pending);
#else
                aligned_cutoff<1>(id, k - lo + 32, end, nr, sizes, threshold, lag, counters);
#endif
#elif defined(SHARED_CUTOFF)
                share_cutoff<1>(id, k - lo + 32, end, nr, sizes, threshold);
#endif
#ifdef SCAN_PROFILE
                cutoff += stamp() - after;
#endif
            };
#endif
#ifdef SPLIT_DIRECT
#ifdef SPLIT_SUFFIX
#ifdef NEMO_WIDE_DIRECT
            const bool compact_suffix = end > ROW_SIZE && !split_direct(end, nr);
#else
            const bool compact_suffix = end > 32768;
#endif
            const bool both = split_scores(end, nr);
            uint32_t threshold[2] = {};
            Counters counters;
#else
            constexpr bool compact_suffix = false;
            const bool both = SPLIT_INDEX_ROWS ? s.early : split_direct(end, nr);
#endif
            const auto hist = get_read_ptr(CUTOFF);
            uint32_t odd_sizes[2] = {};
            if (both && !compact_suffix) {
                clear(hist + 8192);
                clear(hist + 24576);
            }
#ifdef SHORT_SCAN
            uint32_t reserve = 0, issue = 0, barrier = 0, stall = 0, consume_time = 0;
#endif
            const auto consume_odd = [&](uint32_t k) {
#ifdef SHORT_SCAN
                const auto before = stamp();
#endif
                cb_wait_front(SECOND_LOGITS, 1);
#ifdef SHORT_SCAN
                const auto ready = stamp();
                stall += ready - before;
#endif
                invalidate_l1_cache();
#ifdef SPLIT_SUFFIX
                if (QUERIES == 2 || compact_suffix) {
                    for (uint32_t j = 0; j < suffix::half; ++j) {
                        const auto r = j + suffix::half;
                        consume(
                            r,
                            k - lo,
                            start + i - lo,
                            hi - lo,
                            hist + suffix::first + j * suffix::bytes,
                            get_read_ptr(IDS) + r * TOP * 4,
                            hist + suffix::histogram,
                            hist + suffix::histogram + 8192,
                            get_read_ptr(SECOND_LOGITS),
                            odd_sizes[j],
                            threshold[j],
                            counters);
                    }
                    cb_pop_front(SECOND_LOGITS, 1);
#ifdef SHORT_SCAN
                    consume_time += stamp() - ready;
#endif
                    return;
                }
#endif
                const auto scores = words(get_read_ptr(SECOND_LOGITS));
                const auto odd_row = [&](uint32_t j) {
#ifdef SHORT_DIRECT
#ifdef SPLIT_SUFFIX
                    // Q2 never reaches this direct helper.
                    static_assert(QUERIES == 2 || (QUERIES == 4 && SHARDS == 4));
#else
                    static_assert(QUERIES == 4 && SHARDS == 4);
#endif
#ifdef NEMO_WIDE_DIRECT
                    if (end > ROW_SIZE) {
                        return wide_row(1 + 2 * j);
                    }
#endif
                    return get_read_ptr(SORT) + (1 + 2 * j) * 32768;
#else
                    return hist + 131072 + j * direct_mid(end) * 4;
#endif
                };
#ifdef NEMO_FOUR_CONSUME
                if (four_consume::active(!compact_suffix && both, hi - lo)) {
                    if (k + 32 <= start + i + 2) {
                        four_consume::page<1>(scores, words(odd_row(0)) + (k - lo), words(hist + 8192));
                    } else {
                        auto offset = k - lo;
                        add_scores(1, start + i - lo, k - lo, hi - lo, scores, odd_row(0), hist, offset);
                    }
                } else
#elif defined(INTERLEAVE_ROWS)
                if (nr == 4 && k + 32 <= start + i + 2) {
                    add_row_pair<1>(scores, odd_row(0), odd_row(1), hist, odd_sizes[0]);
                    odd_sizes[0] += 32;
                    odd_sizes[1] += 32;
                } else
#endif
                {
                    for (uint32_t j = 0; 1 + 2 * j < nr; ++j) {
                        add_scores(1 + j * 2, start + i - lo, k - lo, hi - lo, scores, odd_row(j), hist, odd_sizes[j]);
                    }
                }
                cb_pop_front(SECOND_LOGITS, 1);
#ifdef SHORT_SCAN
                consume_time += stamp() - ready;
#endif
            };
#endif
#if defined(SPLIT_INDEX) || defined(SPLIT_DIRECT)
#ifndef PEER_INDEX
            // Paired matmul waits for both keys before either score
            // becomes available. Keep that many reads ahead of consume.
#ifdef INDEX_LOOKAHEAD
            // Allow a complete next set of key pages to reach TRISC
            // before consuming scores. Both LOGITS aliases have four
            // slots and IK_RM holds two sets, including burst mode.
#if defined(INDEX_BURST)
            constexpr uint32_t delay = 128;
#elif defined(PAIRED_SCORES) || defined(TAGGED_INDEX)
            constexpr uint32_t delay = 96;
#else
            constexpr uint32_t delay = 64;
#endif
#elif defined(PAIRED_SCORES) || defined(INDEX_BURST)
            constexpr uint32_t delay = 64;
#else
            constexpr uint32_t delay = 32;
#endif
#endif
#if defined(NEMO_CHAIN_RELAY) && NEMO_CHAIN_RELAY == 3
#if !defined(NEMO_SHORT_PACKET) || defined(NEMO_SCORE_AHEAD)
#error "The three-slot chain requires eight short scores and the regular two-page lookahead"
#endif
            bool pending_forward = false;
#endif
            uint32_t next = lo;
#ifdef MASK_PAIRS
            const auto paired_end = lo + mask_pairs::limit(end, nr, start + i - lo + 4, hi - lo);
#endif
#endif
#ifndef PEER_INDEX
#ifdef INDEX_BURST
            constexpr uint32_t step = 64;
#else
            constexpr uint32_t step = 32;
#endif
#endif
            auto fetch_page = [&](uint32_t k, uint32_t dst) {
#ifdef LOCAL_INDEX
                if (k / 32 < history) {
                    const auto page = k / 32;
                    const auto src = index_scratch + index_slot(page);
                    const auto base = index_owner(page, 0);
                    for (uint32_t j = 0; j < SLICES; ++j) {
                        const auto part = (j + id) % SLICES;
                        const auto xy = get_arg_val<uint32_t>(9 + base + part);
                        noc_async_read(get_noc_addr(xy >> 16, xy & 65535, src), dst + part * SLICE_BYTES, SLICE_BYTES);
                    }
                    return;
                }
#endif
                const auto n = k + 32 <= end ? 32 : end - k;
#ifdef TILED_INDEX_CACHE
                index_cache::read_page(ik, slot(k), n, dst, id);
#else
                if (PACKED_KEYS && n == 32) {
                    const auto index = slot(k);
                    for (uint32_t b = 0; b < 8; ++b) {
                        const auto bank = (b + id) & 7;
                        noc_async_read(ik.get_noc_addr(index + bank), dst + bank * 1024, 1024);
                    }
                } else {
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_read(ik.get_noc_addr(slot(k + j)), dst + j * 256, 256);
                    }
                    zero(dst + n * 256, (32 - n) * 256);
                }
#endif
            };
#ifdef SAMPLE_THRESHOLD
#ifdef NEMO_PILOT_BURST
            if (stream.width) {
                credit(REGISTER);
            }
            auto fetch_sample = [&](uint32_t k, bool publish) {
                relay::burst::feed(id, stream, k, publish, fetch_page, credit);
            };
            pilot_bound<1>(id, end, nr, threshold, fetch_sample);
#elif defined(RELAY_PILOT)
            // SUMS is now free above the IQ tiles. No shared read
            // touches the page table before the usual suffix save.
            if (stream.width) {
                credit(REGISTER);
            }
            auto fetch_sample = [&](uint32_t k, uint32_t dst) {
                const auto delta = k - stream.sample;
                if (delta < stream.width) {
                    // The pilot's per-page barrier drained the prior
                    // block before its slot can be released.
                    if (delta && !(delta % (32 * READERS))) {
                        credit(relay::credit(delta / (32 * READERS) - 1));
                    }
                    relay::sample(id, delta, dst);
                } else {
                    fetch_page(k, dst);
                }
            };
            pilot_bound<1>(id, end, nr, threshold, fetch_sample);
            if (stream.width) {
                credit(relay::credit(stream.width / (32 * READERS) - 1));
            }
#elif defined(SHARE_STARTUP)
            // Each replenishment follows the previous read barrier,
            // including the two initial requests and the binned path.
            // A private suffix guarantees a call after the last shared
            // page, so every source gets its credit before the cutoff.
            auto fetch_sample = [&](uint32_t k, uint32_t dst) {
                const auto offset = k - stream.sample;
                if (offset - 32 < stream.width) {
                    if (striped) {
                        stripe::leave(offset / 32 - 1, shared_pages);
                    } else if (!(offset & 32u)) {
                        credit(credit_base(false) + (offset / 64 - 1) % PAIRS);
                    }
                }
                if (offset < stream.width) {
                    copy_shared(offset, dst);
                } else {
                    fetch_page(k, dst);
                }
            };
            pilot_bound<1>(id, end, nr, threshold, fetch_sample);
#elif defined(NEMO_PILOT_POOL)
            pilot_pool::run(id, start, live, end, nr, threshold, fetch_page);
#else
            pilot_bound<1>(id, end, nr, threshold, fetch_page);
#endif
#endif
#ifdef PEER_INDEX
            // Adjacent groups usually score the same 32-key pages. Keep
            // each original shard (and its partial pages) unchanged, but
            // let two readers exchange alternate full pages on chip.
            static_assert(WORKERS % (2 * SHARDS) == 0 && EPOCH == TOKENS);
            const auto side = (id / SHARDS) % 2;
            const auto peer_id = side ? id - SHARDS : id + SHARDS;
            const auto peer_xy = get_arg_val<uint32_t>(9 + peer_id);
            const auto other = scan(peer_id, group_start(0, peer_id) + rank * QUERIES, start, live);
            const auto other_end = start + other.mine + other.count;
            const bool matching = nr == other.count && other_end > TOP && s.early == other.early &&
                                  (SPLIT_INDEX_ROWS || (split_direct(end, nr) && split_direct(other_end, nr)));
            const auto shared_start = lo > other.lo ? lo : other.lo;
            const auto shared_end = hi < other.hi ? hi : other.hi;
            const auto base = get_write_ptr(IK_RM);
            const auto page = [base](uint32_t k, uint32_t origin) { return base + (((k - origin) / 32) % 4) * 8192; };
            const auto ready = get_semaphore(8);
            uint32_t received = 0;
            for (auto k = lo; k < hi;) {
                const bool share = matching && shared_start <= k && k + 64 <= shared_end;
                const auto mine = share ? k + 32 * side : k;
                cb_reserve_back(IK_RM, share ? 8 : 4);
                fetch_page(mine, page(mine, lo));
                // Finish reading the preceding scores before sending a
                // page. The exchange then guarantees both peers have
                // released those key slots before either can wrap.
                for (; next < k; next += 32) {
#ifdef SPLIT_DIRECT
                    if (both) {
                        consume_odd(next);
                    }
#endif
#ifdef SPLIT_INDEX
                    if (!s.early) {
                        ingest(next);
                    }
#endif
                }
                noc_async_read_barrier();
                if (share) {
                    auto peer = [&](uint32_t addr) { return get_noc_addr(peer_xy >> 16, peer_xy & 65535, addr); };
                    noc_async_write(page(mine, lo), peer(page(mine, other.lo)), 8192);
                    noc_async_write_barrier();
                    noc_semaphore_inc(peer(ready), 1);
                    noc_async_atomic_barrier();
                    ++received;
                    noc_semaphore_wait_min(words(ready), received);
                    cb_push_back(IK_RM, 4);
                }
                cb_push_back(IK_RM, 4);
                k += share ? 64 : 32;
            }
#else
#ifdef TAGGED_INDEX
            // Each tag owns one 8 KiB slot. The previous request
            // also counts against the queue while reserving the next.
            reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
            const auto key_base = get_write_ptr(IK_RM);
            uint32_t previous = 0;
            auto publish = [&]() {
                noc_async_read_barrier_with_trid(previous);
                cb_push_back(IK_RM, 4);
            };
#endif
            for (uint32_t k = lo; k < hi; k += step) {
#ifdef TAGGED_INDEX
                cb_reserve_back(IK_RM, previous ? 8 : 4);
                const uint32_t page = ((k - lo) / 32) % 4;
                noc_async_read_set_trid(1 + page);
                fetch_page(k, key_base + page * 8192);
                noc_async_read_set_trid(0);
                if (previous) {
                    publish();
                }
                previous = 1 + page;
#else
#ifdef SCAN_EVENTS
                if (!s.early && k == begin_shared && begin_shared < end_shared) {
                    events[12] = stamp() - entered;
                    snapshot(0);
                }
#endif
                const bool second = step == 64 && k + 32 < hi;
                const auto pages = second ? 8u : 4u;
#ifdef SCAN_PROFILE
                const auto begin = stamp();
#endif
#ifdef FLOW_RING
                const bool from_ring = begin_shared <= k && k < end_shared;
                if (!from_ring) {
                    cb_reserve_back(IK_RM, 4);
                } else if (k == begin_shared) {
                    suffix_begin = end_shared;
                    ring::save_suffix(pt, end_shared, hi);
                    if (!striped && !stream.width) {
                        credit(REGISTER);
                    }
                }
#elif defined(RING_PAIRS)
                const bool from_ring = ring_active && begin_shared <= k && k < end_shared;
                if (from_ring && k == begin_shared) {
                    suffix_begin = end_shared;
                    ring::enter(pt, end_shared, hi, credit);
                }
                cb_reserve_back(from_ring ? RING_INPUT : IK_RM, 4);
#elif defined(CONSUME_MULTICAST)
                const bool shared = begin_shared <= k && k < end_shared;
                cb_reserve_back(shared ? SOURCE_RM : IK_RM, pages);
#else
                cb_reserve_back(IK_RM, pages);
#endif
#ifdef SCAN_PROFILE
                const auto reserved = stamp();
                reserve += reserved - begin;
#endif
                const auto dst = get_write_ptr(IK_RM);
#ifdef MULTICAST_INDEX
#ifdef FLOW_RING
                if (from_ring) {
#ifdef NEMO_RESIDENT_FOUR
                    if (resident_four::active(start, live)) {
                        // Registration saved the suffix and the table is
                        // dead. Drain both outstanding direct pages before
                        // reusing IK_RM, IK, and TEMP for the common span.
                        for (; next < begin_shared; next += 32) {
                            ingest(next);
                        }
                        const auto cost = resident_four::read(
                            resident_four::plan(id, rank, start),
                            start + i - lo,
                            hi - lo,
                            sizes,
                            threshold,
                            counters,
                            credit);
#ifdef SCAN_PROFILE
                        issue += cost.issue;
                        stall += cost.stall;
                        consume_time += cost.consume;
                        cutoff += cost.cutoff;
#else
                        (void)cost;
#endif
                        k = end_shared - step;
                        next = end_shared;
                        continue;
                    }
#endif
#if defined(NEMO_IDLE_BINS) && defined(NEMO_SCORE_AHEAD)
                    if (start >= 262144 && end_shared - 64 <= paired_end) {
                        idle_bins::prepare<RING_INPUT>(next - lo, end, sizes, counters.bins);
                    }
#endif
#if defined(RELAY_PILOT) || defined(NEMO_PILOT_BURST)
                    relay::issue(id, stream.width + k - begin_shared, stream.size() / 32, credit, stream.width / 32);
#elif defined(NEMO_CHAIN_RELAY) && NEMO_CHAIN_RELAY == 3
                    chain::issue(id, k - begin_shared, stream.size() / 32, loader, pending_forward);
#elif defined(NEMO_CHAIN_RELAY)
                    chain::issue(id, k - begin_shared, stream.size() / 32, loader);
#elif defined(RELAY_RING)
                    relay::issue(id, k - begin_shared, stream.size() / 32, credit);
#else
                    ring::issue_group(k - begin_shared, shared_pages, striped);
#endif
                } else
#elif defined(CONSUME_MULTICAST)
                if (shared) {
                    const auto delta = k - begin_shared;
                    if (!(delta & 32u)) {
                        noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), delta / 64 + 1);
                    }
                    // No pending NoC copy. Publish before consuming the
                    // previous score, allowing the next tilization to start.
                    cb_push_back(SOURCE_RM, pages);
                } else
#else
#ifdef SHARE_STARTUP
                const auto delta = stream.scan_offset(k);
                const bool shared = delta < stream.size();
#else
                const auto delta = k - begin_shared;
#ifdef DETACH_AT
                const bool shared = !detached && begin_shared <= k && k < end_shared;
#else
                const bool shared = begin_shared <= k && k < end_shared;
#endif
#endif
#ifndef RING_PAIRS
                const auto pair = delta / 64;
                const auto slot = pair % PAIRS;
                const bool odd = (delta & 32) != 0;
#endif
#ifdef RING_PAIRS
                if (from_ring) {
                    ring::issue(delta);
                } else
#endif
                    if (shared) {
                    copy_shared(delta, dst);
                } else
#endif
#endif
                {
                    fetch_page(k, dst);
                    if (second) {
                        fetch_page(k + 32, dst + 8192);
                    }
                }
#ifdef SCAN_PROFILE
                issue += stamp() - reserved;
#endif
#endif
#ifdef SPLIT_DIRECT
                if (both && k >= lo + delay) {
                    for (uint32_t j = 0; j < step; j += 32) {
                        consume_odd(next);
                        next += 32;
                    }
                }
#endif
#ifdef PREFETCH_INDEX
                // The preceding tile needs no more keys. Its compaction
                // can run while the bank requests are in flight.
#ifdef MASK_PAIRS
#ifdef NEMO_SCORE_AHEAD
                // Shared full windows have an 8192-key pilot. All
                // scores through end_shared - 64 are complete and
                // non-terminal. Leave both private edges to ingest().
                if (from_ring && start >= 262144 && end_shared - 64 <= paired_end) {
                    const auto remaining = end_shared - k;
                    const auto sent = k + (remaining < ring::KEYS ? remaining : ring::KEYS);
                    const auto stop = lo + score_ahead::target(sent - lo, sent == end_shared);
                    while (next < stop) {
                        const auto processed = next - lo;
                        const auto count = score_ahead::batch(processed, stop - lo);
#ifdef SCAN_PROFILE
                        const auto before = stamp();
#endif
                        cb_wait_front(SECOND_LOGITS, count);
#ifdef SCAN_PROFILE
                        const auto ready = stamp();
                        stall += ready - before;
#endif
                        invalidate_l1_cache();
                        const auto input = get_read_ptr(SECOND_LOGITS);
                        const auto hist = get_read_ptr(CUTOFF) + 65536;
#ifdef NEMO_SHORT_PACKET
                        constexpr uint32_t stride = 2048;
#else
                        constexpr uint32_t stride = 4096;
#endif
                        for (uint32_t j = 0; j < count; ++j) {
                            mask_pairs::page<1>(
                                input + j * stride,
                                processed + j * 32,
                                start + i - lo,
                                hi - lo,
                                hist + 65536,
                                hist,
                                sizes,
                                threshold,
                                counters);
                        }
                        cb_pop_front(SECOND_LOGITS, count);
                        next += count * 32;
#ifdef SCAN_PROFILE
                        const auto after = stamp();
                        consume_time += after - ready;
#endif
                        if (!((next - lo) & 2047u)) {
#ifdef NEMO_IDLE_BINS
                            share_cutoff<1>(id, next - lo, end, nr, sizes, threshold, &counters.bins);
#else
                            share_cutoff<1>(id, next - lo, end, nr, sizes, threshold);
#endif
                        }
#ifdef SCAN_PROFILE
                        cutoff += stamp() - after;
#endif
                    }
                    k = sent - 32;
                    continue;
                }
#endif
                // Both scores are already backed by two published key pages.
                // Skip the following ring tick only if it has no group DMA,
                // credit or registration work, including shifted group starts.
                static_assert(delay == 64 && step == 32 && ring::KEYS == 192);
                if (from_ring && k + 64 <= end_shared && !((next - lo) & 32u) && next < paired_end &&
                    (k - begin_shared + 32) % ring::KEYS != 0) {
#ifdef SCAN_PROFILE
                    const auto before = stamp();
#endif
#ifdef NEMO_IDLE_BINS
                    idle_bins::prepare<SECOND_LOGITS>(next - lo, end, sizes, counters.bins);
#endif
                    cb_wait_front(SECOND_LOGITS, 2);
#ifdef SCAN_PROFILE
                    const auto ready = stamp();
                    stall += ready - before;
#endif
                    const auto hist = get_read_ptr(CUTOFF) + 65536;
                    mask_pairs::consume_pair<1>(
                        next - lo, start + i - lo, hi - lo, hist + 65536, hist, sizes, threshold, counters);
                    next += 64;
                    k += 32;
#ifdef SCAN_PROFILE
                    const auto after = stamp();
                    consume_time += after - ready;
#endif
                    if (!((next - lo) & 2047u)) {
#ifdef NEMO_IDLE_BINS
                        share_cutoff<1>(id, next - lo, end, nr, sizes, threshold, &counters.bins);
#else
                        share_cutoff<1>(id, next - lo, end, nr, sizes, threshold);
#endif
                    }
#ifdef SCAN_PROFILE
                    cutoff += stamp() - after;
#endif
                    continue;
                }
#endif
#ifdef NEMO_RESIDENT_FOUR
                // The resident loop starts its suffix with no direct
                // input outstanding. Re-prime the original lookahead.
                if (!s.early && k >= next + delay) {
#else
                if (!s.early && k >= lo + delay) {
#endif
                    for (uint32_t j = 0; j < step; j += 32) {
                        ingest(next);
                        next += 32;
                    }
                }
#endif
#ifndef TAGGED_INDEX
#ifdef SCAN_PROFILE
                const auto wait_begin = stamp();
#endif
#ifdef RING_PAIRS
                if (!from_ring)
#elif defined(CONSUME_MULTICAST)
                if (!shared)
#endif
                {
                    noc_async_read_barrier();
                    cb_push_back(IK_RM, pages);
                }
#if defined(MULTICAST_INDEX) && !defined(CONSUME_MULTICAST) && !defined(FLOW_RING)
#ifdef STRIPED_TAIL
                if (striped && shared) {
                    stripe::leave(delta / 32, shared_pages);
                }
#endif
#ifndef RING_PAIRS
                // The source can only wrap after every reader released
                // both pages. No acknowledgement for the final send.
                if (!striped && shared && odd && delta + 64 * PAIRS < stream.size()) {
                    credit(credit_base(other_stream(id)) + slot);
#ifdef DETACH_AT
                    // This pair has been copied and credited. No later
                    // consumer access to the shared slots is possible.
                    if ((pair & 3u) == 0 && (busy[0] || busy[1])) {
                        detached = true;
#ifdef SCAN_EVENTS
                        events[13] = stamp() - entered;
                        events[14] = pair + 1;
#endif
                        busy[2] = 1;
                        for (uint32_t j = 0; j < PAIRS; ++j) {
                            const auto sem = get_semaphore(credit_base(other_stream(id)) + j);
                            noc_semaphore_inc(get_noc_addr(loader >> 16, loader & 65535, sem), depart_after(pair, j));
                        }
                        noc_async_atomic_barrier();
                    }
#endif
                }
#endif
#endif
#ifdef SCAN_PROFILE
                barrier += stamp() - wait_begin;
#endif
#endif
#if defined(SPLIT_INDEX) && !defined(PREFETCH_INDEX)
                if (k >= lo + delay) {
                    for (uint32_t j = 0; j < step; j += 32) {
                        ingest(next);
                        next += 32;
                    }
                }
#endif
            }
#ifdef TAGGED_INDEX
            if (previous) {
                publish();
            }
#endif
#endif
#ifdef SPLIT_DIRECT
            if (both) {
                for (; next < hi; next += 32) {
                    consume_odd(next);
                }
#ifdef SHORT_SCAN
                const auto release = stamp();
#endif
#ifdef LOCAL_INDEX
                // Every full-history page has passed its read barrier. Do
                // not release either selector until all remote readers
                // have returned the shared range in CUTOFF.
                if (history) {
                    cache_barrier(id, 2);
                }
#endif
#ifdef SHORT_SCAN
                auto timing = words(get_read_ptr(INFO) + 1024);
                timing[0] = reserve;
                timing[1] = issue;
                timing[2] = barrier;
                timing[3] = stall;
                timing[4] = consume_time;
                timing[5] = stamp() - release;
#endif
                const auto gate = words(get_semaphore(4));
                noc_semaphore_set(gate, 1);
#ifdef PARALLEL_SELECT
                if (!compact_suffix && start + i + id % SHARDS >= TOP) {
                    parallel_select<false>(id, start + i, get_read_ptr(IDS));
                }
#elif !defined(SHORT_DIRECT)
                // Only the direct merge needs the peer's complete row.
                // The compact path has already delivered its own lists.
                if (!compact_suffix) {
                    noc_semaphore_wait(gate, 2);
                    invalidate_l1_cache();
                    select_direct<1>(id, start + i, nr, get_read_ptr(IDS), hist, get_read_ptr(SORT));
                    noc_semaphore_set(gate, 3);
                }
#endif
            }
#endif
#ifdef SPLIT_INDEX
            if (!s.early) {
                for (; next < hi; next += 32) {
                    ingest(next);
                }
#ifdef RING_PAIRS
                if (ring_active) {
                    ring::restore(loader, pt, needed, credit);
                    suffix_begin = ~0u;
                }
#endif
#ifdef SCAN_EVENTS
                const auto finished = stamp();
                snapshot(6);
                events[15] = finished - entered;
#ifdef RELAY_RING
                // The restore has finished copying eight loader profile
                // words. Its final two words are reserved for this reader.
                events[30] = table_done - table_start;
                events[31] = setup_done - table_done;
#endif
                events[16] = counters.selection;
                events[17] = (end_shared - begin_shared) / 64;
                events[18] = (hi - lo + 31) / 32;
#endif
#ifdef DETACH_AT
                if (detached) {
                    // The multicast rectangle still covers our slots.
                    // Wait until the final payload has landed before
                    // releasing those addresses for attention.
                    noc_semaphore_wait_min(words(get_semaphore(ARRIVED)), (end_shared - begin_shared) / 64);
                }
#endif
#ifdef SCAN_PROFILE
#ifdef SCAN_EVENTS
                events[19] = stamp() - finished;
#endif
                profile_data[0] = reserve;
                profile_data[1] = issue;
                profile_data[2] = barrier;
                profile_data[3] = stall;
                profile_data[4] = consume_time;
                profile_data[5] = cutoff;
#endif
                noc_semaphore_set(words(get_semaphore(4)), 1);
#ifdef SPLIT_MERGE
                cb_wait_front(MERGE_READY, 1);
                invalidate_l1_cache();
                merge_rows<1>(id, start + i, nr, get_read_ptr(IDS));
                cb_reserve_back(MERGE_DONE, 1);
                cb_push_back(MERGE_DONE, 1);
#endif
#if defined(RELAY_RING) && !defined(NEMO_CHAIN_RELAY)
                // A peer can still be pulling the last tiles. Q cannot
                // reuse SUMS until the loader has drained those reads.
                if (ring_active) {
                    relay::finish(stream.size() / 32);
                }
#endif
            }
#endif
        }
        if (sparse) {
            cb_wait_front(IDS, ID_PAGES);
            invalidate_l1_cache();
        }
        const auto work = dense ? uint32_t(packed != 0) : live_rows(first, id, live, rank);
        for (uint32_t r = 0; r < work; ++r) {
            const auto row = dense ? id * 8 + packed - 1 : query_row(first, id, r, rank);
            const uint32_t count = attention_count(start + row + 1);
            const auto valid = length(count);
            const auto cut = valid % 32;
            cb_reserve_back(Q_RM, 8);
            const auto q = get_write_ptr(Q_RM);
            if (dense) {
                for (uint32_t j = 0; j < packed; ++j) {
                    noc_async_read(x.get_noc_addr(id * 8 + j), q + j * 2048, 2048);
                }
                zero(q + packed * 2048, (8 - packed) * 2048);
            } else if constexpr (ALL_HEADS) {
                if (r == 0) {
                    noc_semaphore_wait_min(words(get_semaphore(DELIVERED)), 3 * LOCAL_ROWS);
                }
                for (uint32_t h = 0; h < 4; ++h) {
                    const auto src = h == rank ? x.get_noc_addr(row) : get_noc_addr(inbox(get_read_ptr(IDS), r, h));
                    noc_async_read(src, q + h * 2048, 2048);
                }
                zero(q + 8192, 8192);
            } else {
                noc_async_read(x.get_noc_addr(row), q, 2048);
                zero(q + 2048, 7 * 2048);
            }
            cb_reserve_back(MASK, 1);
            zero(get_write_ptr(MASK), 2048);
            noc_async_read_barrier();
            if (dense) {
                auto p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(MASK));
                for (uint32_t h = 0; h < packed * 4; ++h) {
                    const uint32_t valid_cols = (start + id * 8) % 32 + h / 4 + 1;
                    for (uint32_t c = valid_cols; c < 32; ++c) {
                        p[h / 16 * 512 + c / 16 * 256 + h % 16 * 16 + c % 16] = 0xf149;
                    }
                }
            } else if (cut) {
                auto p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(MASK));
                for (uint32_t c = cut; c < 32; ++c) {
                    for (uint32_t h = 0; h < HEADS; ++h) {
                        p[(c / 16) * 256 + h * 16 + c % 16] = 0xf149;
                    }
                }
            }
            cb_push_back(Q_RM, 8);
            cb_push_back(MASK, 1);
#ifdef SPLIT_KV
            gather_half<0>(count, get_read_ptr(IDS) + r * TOP * 4, tmp);
#else
            // Cache the physical gather indices once for both passes.
            auto physical = words(tmp);
            for (uint32_t j = 0; j < valid; ++j) {
                const auto token = count > TOP ? words(get_read_ptr(IDS))[r * TOP + j] : j;
                physical[j] = slot(token);
            }
            for (uint32_t pass = 0; pass < 2; ++pass) {
                const auto bound = pass == 0 ? index_tiles(valid) * 32 : groups(count) * 256;
                for (uint32_t k = 0; k < bound; k += 32) {
                    const auto n = k >= valid ? 0 : (k + 32 <= valid ? 32 : valid - k);
#ifdef BFP8_CACHE
                    packed_kv::gather<256>(kv, [&](uint32_t j) { return physical[k + j]; }, n, pass);
#else
                    cb_reserve_back(DATA, 8);
                    const auto dst = get_write_ptr(DATA);
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_read(kv.get_noc_addr(physical[k + j]) + pass * 512, dst + j * 512, 512);
                    }
                    zero(dst + n * 512, (32 - n) * 512);
                    noc_async_read_barrier();
                    cb_push_back(DATA, 8);
#endif
                }
            }
#endif
        }
        if (sparse) {
            cb_pop_front(IDS, ID_PAGES);
        }
    }
}
