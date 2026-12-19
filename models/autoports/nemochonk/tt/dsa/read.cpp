// SPDX-License-Identifier: Apache-2.0
#include "noc.hpp"
#include "index_cache.hpp"
#include "key_bursts.hpp"
#include "cache_io.hpp"
#ifdef DSA_BATCH_NORM
#include "norm_io.hpp"
#endif

#ifdef NEMO_TABLE_RELAY
namespace dsa {
// Each group runs one round. Only peer 0 uses semaphore 3 for
// projection release. Keep it out of relay destinations, and at B16
// give it a separate read because it may also join the key norms.
constexpr uint32_t table_leader(uint32_t id) { return GROUPS == 4 && id && id < 8 ? 1 : id & ~7u; }

inline void relay_table(uint32_t id, uint32_t table, uint32_t bytes) {
    const auto src = table_leader(id);
    if (src == id) {
        for (uint32_t i = id + 1; i < N && table_leader(i) == id; ++i) {
            signal(peer(i), 3);
        }
        noc_async_atomic_barrier();
    } else {
        wait_for(3, 1);
        noc_async_read(at(peer(src), table), table, bytes);
        noc_async_read_barrier();
    }
}
}  // namespace dsa
#endif

#ifdef NEMO_DSA_W2_GATE
namespace dsa {
inline void release_down(uint32_t id) {
    if (id < 24) {
        signal(get_arg_val<uint32_t>(79), 6);
        noc_async_atomic_barrier();
    }
}
}  // namespace dsa
#endif

#ifdef SHARE_TABLE
namespace dsa {
constexpr uint32_t PAGE_TABLE_READY = 15;

// One DRAM page contains the entire table. Split the transfer between
// workers, then rotate the target by id so no receiver is a hot spot.
// Aligned offsets keep the NoC reads within the user's own table row.
inline void share_table(uint32_t id, uint64_t src, uint32_t table, uint32_t bytes) {
    constexpr uint32_t alignment = 64;
    const auto slice = (bytes + alignment * N - 1) / (alignment * N) * alignment;
    const auto offset = id * slice;
    if (offset < bytes) {
        const auto addr = table + offset;
        const auto n = bytes - offset < slice ? bytes - offset : slice;
        noc_async_read(src + offset, addr, n);
        noc_async_read_barrier();
        for (uint32_t step = 1; step < N; ++step) {
            noc_async_write(addr, at(peer((id + step) % N), addr), n);
        }
        noc_async_write_barrier();
    }
    for (uint32_t step = 0; step < N; ++step) {
        signal(peer((id + step) % N), PAGE_TABLE_READY);
    }
    noc_async_atomic_barrier();
}
}  // namespace dsa
#endif

#ifdef NEMO_BATCH_DUPLEX
#include "duplex.hpp"
#endif

void kernel_main() {
    using namespace dsa;
    constexpr uint32_t batch = get_compile_time_arg_val(0);
    constexpr uint32_t block = get_compile_time_arg_val(1);
    constexpr uint32_t pos_bytes = get_compile_time_arg_val(2), table_bytes = get_compile_time_arg_val(3);
    constexpr uint32_t stride = get_compile_time_arg_val(4);
    constexpr auto pa = TensorAccessorArgs<5>();
    constexpr auto ta = TensorAccessorArgs<pa.next_compile_time_args_offset()>();
    constexpr auto ka = TensorAccessorArgs<ta.next_compile_time_args_offset()>();
    constexpr auto ia = TensorAccessorArgs<ka.next_compile_time_args_offset()>();
#ifdef DSA_BATCH_NORM
#ifdef NEMO_BATCH_KEY_PREFETCH
    static_assert(batch == 16 && N == 16 && GROUPS == 4 && block == 32 && rounds(batch) == 1);
    // Input normalization and the join must still start immediately.
    const bool key_worker = get_arg_val<uint32_t>(0) / N == 1;
    if (!key_worker) {
        normalize_index(TensorAccessorArgs<ia.next_compile_time_args_offset()>(), stride);
    }
#else
    normalize_index(TensorAccessorArgs<ia.next_compile_time_args_offset()>(), stride);
#endif
#endif
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(73), pos_bytes);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(74), table_bytes);
#ifdef NEMO_KV_PHASE
    const auto cache = packed_kv::BankOrder{TensorAccessor(ka, get_arg_val<uint32_t>(75), packed_kv::bytes)};
#else
    const auto cache = TensorAccessor(ka, get_arg_val<uint32_t>(75), packed_kv::bytes);
#endif
    const auto keys = TensorAccessor(ia, get_arg_val<uint32_t>(76), 256);
#ifdef NEMO_DSA_DIRECT_TILES
    // After the normal W1 join, all 24 projection readers have finished
    // with their input shards. The next expert program runs only after
    // both this reader and its final DMA have completed.
    static_assert(batch == 1 && N == 64 && QUERY_GROUP == 8);
    constexpr uint32_t prefix = NEMO_DSA_DIRECT_TILES;
    static_assert(prefix <= 80 && prefix % 4 == 0);
    auto expert = [](uint32_t first, uint32_t stop) {
        if (first == stop || !get_arg_val<uint32_t>(79)) {
            return false;
        }
        const auto dst = get_arg_val<uint32_t>(80);
        const auto bank = get_arg_val<uint32_t>(81);
        const auto slot = get_arg_val<uint32_t>(82);
        const auto base = get_arg_val<uint32_t>(83);
        const auto src = get_noc_addr_from_bank_id<true>(bank, base) + slot * 96 * 2048;
        for (uint32_t off = first * 2048; off < stop * 2048; off += 8192) {
            noc_async_read_one_packet(src + off, dst + off, 8192, noc_index, slot);
        }
        return true;
    };
#endif
    const auto id = get_arg_val<uint32_t>(0) % N;
    const auto group = get_arg_val<uint32_t>(0) / N;
    const auto bx = get_arg_val<uint32_t>(1);
#ifdef BFP8_CACHE
    cb_reserve_back(48, 1);
#endif
    cb_reserve_back(SCRATCH, 1);
    const auto scratch = get_write_ptr(SCRATCH);
    noc_async_read(pos.get_noc_addr(0), scratch, pos_bytes);
    // Fixed coefficient tiles can be prepared while the projections run.
    if (id < HEADS) {
        cb_reserve_back(ONES, 1);
        zero(get_write_ptr(ONES), 2048);
    }
    if (combines(id)) {
        cb_reserve_back(COMBINE, 1);
        zero(get_write_ptr(COMBINE), 2048);
    }
    noc_async_read_barrier();
    if (id < HEADS) {
        auto p = words(get_write_ptr(ONES));
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t c = 0; c < 8; ++c) {
                p[f * 128 + c] = 0x3f803f80;
            }
        }
        cb_push_back(ONES, 1);
    }
    if (combines(id)) {
        // [I4 I4 ... I4] @ stacked rows. Accumulate eight such products.
        auto p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(COMBINE));
        for (uint32_t h = 0; h < 4; ++h) {
            for (uint32_t c = h; c < 32; c += 4) {
                p[(c / 16) * 256 + h * 16 + c % 16] = 0x3f80;
            }
        }
        cb_push_back(COMBINE, 1);
    }

#ifdef TP_INDEX
    static_assert(batch == 1 && GROUPS == 1);
#elif defined(OWNER_INDEX)
#ifdef DSA_OWNER_HEADS
    static_assert(rounds(batch) == 1 || rounds(batch) == 2);
#else
    static_assert(batch == 16 && GROUPS == 4);
#endif
    cb_reserve_back(TP_BUFFER, 1);
    invalidate_l1_cache();
#ifndef DSA_OWNER_HEADS
    bool sparse_batch = false;
    for (uint32_t row = 0; row < batch; ++row) {
        sparse_batch |= static_cast<int32_t>(words(scratch)[row]) >= static_cast<int32_t>(TOPK);
    }
    if (!sparse_batch && !id && !group) {
        noc_semaphore_inc(at(get_arg_val<uint32_t>(78), get_semaphore(TP_READY)), N * GROUPS + 1);
        noc_async_atomic_barrier();
    }
#endif
#endif
#if defined(TP_INDEX) || defined(OWNER_INDEX)
    // The extra fabric worker publishes its rank during projection.
    wait_for(TP_RANK, 1);
    invalidate_l1_cache();
    const auto rank = words(get_semaphore(TP_RANK))[0] - 1;
#endif
    static_assert(batch % GROUPS == 0);
    for (uint32_t t = 0; t < rounds(batch); ++t) {
#ifdef DSA_OWNER_HEADS
        const auto wave = rank * rounds(batch) + t;
        constexpr bool local = true;
#elif defined(OWNER_INDEX)
        // Work on our own four users first. Their QK/PV tail overlaps
        // the broadcast of their selected IDs to the other three ranks.
        const auto wave = (rank + t) % 4;
        const bool local = t == 0;
#else
        const auto wave = t;
        constexpr bool local = true;
#endif
        const auto b = wave * GROUPS + group;
        invalidate_l1_cache();
        const auto absolute = words(scratch)[b];
        const bool active = static_cast<int32_t>(absolute) >= 0;
        const uint32_t count = active ? absolute + 1 : 0;
#ifdef NEMO_DSA_WAVES
        static_assert(batch == 1 && N == 64 && GROUPS == 1);
#ifdef NEMO_INDEX_LEAD
        const auto relay = get_arg_val<uint32_t>(80);
#else
        const auto relay = get_arg_val<uint32_t>(79);
#endif
        if (count <= TOPK) {
            // No sparse scan. All readers use the same count. Mark the
            // timed path before the relay would start its 48k transfer.
            noc_semaphore_inc(at(relay, get_semaphore(8)), N);
            noc_async_atomic_barrier();
        }
#endif
#ifdef NEMO_EARLY_INDEX
        static_assert(batch == 1 && QUERY_GROUP == 8);
        const bool overlap = count > TOPK;
#else
        constexpr bool overlap = false;
#endif
        const auto pt = scratch + 2048;
        const auto needed = ((absolute / block + 1) * 4 + 63) & ~63u;
        const auto bytes = needed < table_bytes ? needed : table_bytes;
#ifdef NEMO_TABLE_RELAY
        static_assert(rounds(batch) == 1 && (batch == 1 || batch == 16));
        const bool shared = table_leader(id) != id;
#elif defined(SHARE_TABLE)
        static_assert(batch == 1 && GROUPS == 1);
        const bool shared = active && bytes > 16384;
        if (shared) {
            share_table(id, table.get_noc_addr(b), pt, bytes);
        }
#else
        constexpr bool shared = false;
#endif
        if (active && !shared) {
            noc_async_read(table.get_noc_addr(b), pt, bytes);
        }
        cb_reserve_back(Q_RM, 8);
        const auto query = get_write_ptr(Q_RM);
        zero(query + HEADS * 512, (32 - HEADS) * 512);
#ifdef QUERY_GROUP
        static_assert(HEADS == 4 && N == 64 && batch == 1 && N % QUERY_GROUP == 0);
        const auto leader = (id / QUERY_GROUP) * QUERY_GROUP;
        cb_reserve_back(INFO, 1);
        const auto info = get_write_ptr(INFO);
#ifdef NEMO_INDEX_LEAD
        // Hand immutable addresses to BRISC before waiting for the key.
        // It alone produces IQ_RM on this schedule.
#ifdef NEMO_LOG_KEY_VC
        // This schedule inherits the channel. Record it before INFO is
        // published since BRISC no longer waits on the key reader.
        static_assert(noc_mode == DM_DEDICATED_NOC);
        const auto vc = (NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL) >> 13) & 3;
        words(info)[7] = 0x5a000000 | (noc_index << 8) | (vc << 4) | vc;
#endif
        if (overlap) {
            words(info)[0] = count;
            words(info)[4] = get_arg_val<uint32_t>(70);
            words(info)[5] = get_arg_val<uint32_t>(72);
            cb_push_back(INFO, 1);
        }
#else
        if (count > TOPK) {
            cb_reserve_back(IQ_RM, 4);
            zero(get_write_ptr(IQ_RM), 8192);
        }
#endif
#endif
        noc_async_read_barrier();
#ifdef NEMO_TABLE_RELAY
        if (active) {
            relay_table(id, pt, bytes);
        }
#elif defined(SHARE_TABLE)
        if (shared) {
            wait_for(PAGE_TABLE_READY, N);
        }
#endif
        invalidate_l1_cache();
        auto physical = [&](uint32_t token) { return words(pt)[token / block] * block + token % block; };
#ifdef NEMO_PREFETCH_KEYS
        // At B16 each worker handles one stripe of one owned user. Fill
        // only its historical pages, skipping the final page whenever it
        // contains the key still being projected. The ring is empty here
        // and can hold all outstanding writes before the first IQ arrives.
#ifdef NEMO_SINGLE_HISTORY
        // Replicated history at B1 uses all 64 workers. Each core
        // has one stripe, and the same exclusion of the newest key.
        static_assert(batch == 1 && N == 64 && GROUPS == 1 && block == 32 && QUERY_GROUP == 8);
#else
        static_assert(batch == 16 && N == 16 && GROUPS == 4 && block == 32);
#endif
        uint32_t early_pages = 0;
#ifdef NEMO_TP_HISTORY
        // A long scan owns a quarter of the page table on this rank.
        // The final logical page may still be receiving its newest key.
        if (count >= TP_MINIMUM) {
            const auto stripe = history_stripe(count, rank, id);
            const uint32_t first = stripe.first, tiles = stripe.tiles;
#else
        if (count > TOPK) {
            const uint32_t first = stripe_start(count, id);
            const uint32_t tiles = stripe_tiles(count, id);
#endif
            const auto base = get_write_ptr(IK_RM);
            while (early_pages < NEMO_PREFETCH_KEYS && early_pages < tiles &&
                   first + 32 * (early_pages + 1) <= absolute) {
                const auto index = physical(first + 32 * early_pages);
                cb_reserve_back(IK_RM, 4 * (early_pages + 1));
                for (uint32_t j = 0; j < 8; ++j) {
                    const auto bank = (id + j) & 7;
                    noc_async_read(keys.get_noc_addr(index + bank), base + early_pages * 8192 + bank * 1024, 1024);
                }
                ++early_pages;
                if (!(early_pages % 4)) {
                    noc_async_read_barrier();
                }
            }
            if (early_pages) {
                noc_async_read_barrier();
                cb_push_back(IK_RM, early_pages * 4);
            }
        }
#else
        constexpr uint32_t early_pages = 0;
#endif
#ifdef NEMO_BATCH_KEY_PREFETCH
        // The lookahead excludes the current key's page. It depends
        // only on positions, rank and immutable history, never on W1.
        if (key_worker) {
            normalize_index(TensorAccessorArgs<ia.next_compile_time_args_offset()>(), stride);
        }
#endif
#ifdef NEMO_BATCH_W2_GATE
        static_assert(batch == 16 && N == 16 && GROUPS == 4 && rounds(batch) == 1);
        auto release_weight = []() {
            if (get_arg_val<uint32_t>(0) >= 40) {
                signal(get_arg_val<uint32_t>(79), 6);
                noc_async_atomic_barrier();
            }
        };
#endif
        auto publish_cache = [&](uint32_t user, uint32_t slot) {
            const uint32_t tmp = scratch + 256;
            noc_async_read(at(bx, get_arg_val<uint32_t>(68) + user * stride), tmp, 512);
            noc_async_read(at(bx, get_arg_val<uint32_t>(69) + user * stride), tmp + 512, 512);
            noc_async_read(at(bx, get_arg_val<uint32_t>(71) + user * stride), tmp + 1024, 256);
            noc_async_read_barrier();
#ifdef BFP8_CACHE
            packed_kv::store(cache, slot, tmp);
#else
            noc_async_write(tmp, cache.get_noc_addr(slot), 1024);
#endif
#ifdef TILED_INDEX_CACHE
            index_cache::store(keys, slot, tmp + 1024, tmp + 1280);
#else
            noc_async_write(tmp + 1024, keys.get_noc_addr(key_bursts::slot(slot)), 256);
#endif
            noc_async_write_barrier();
        };
        if (id == 0) {
#ifdef DSA_OWNER_HEADS
            wait_for(3, 1 + 16 * t);
            if (!group && !t) {
                signal(get_arg_val<uint32_t>(78), TP_READY);
                noc_async_atomic_barrier();
            }
#elif defined(NEMO_EARLY_INDEX)
#ifdef NEMO_INDEX_LEAD
            // IK contributes 16, the six IQ stripes two each, and W1
            // contributes one. Both movers only read the counter.
            wait_for(3, overlap ? 16 : 29);
#else
            // The six index-query stripes and the index LayerNorm
            // each contribute two units. The original release adds
            // the low bit and is still required before reading QKV.
            wait_for(3, overlap ? 14 : 15);
#endif
            if (overlap) {
                const auto tmp = scratch + 256;
                noc_async_read(at(bx, get_arg_val<uint32_t>(71)), tmp, 256);
                noc_async_read_barrier();
#ifdef TILED_INDEX_CACHE
                index_cache::store(keys, physical(absolute), tmp, tmp + 256);
#else
                noc_async_write(tmp, keys.get_noc_addr(key_bursts::slot(physical(absolute))), 256);
#endif
                noc_async_write_barrier();
            }
#else
            wait_for(3, 1 + 8 * t);
#endif
            if (active && !overlap) {
                publish_cache(b, physical(absolute));
            }
#ifdef BFP8_CACHE
            if (!active) {
                packed_kv::store(cache, 0, 0, false);
            }
#endif
#ifdef QUERY_GROUP
            constexpr uint32_t step = QUERY_GROUP;
#else
            constexpr uint32_t step = 1;
#endif
            for (uint32_t worker = step; worker < N; worker += step) {
                signal(peer(worker), 4);
            }
            noc_async_atomic_barrier();
        } else {
            wait_for(4, HEADS == 16 ? 2 * t + 1 : t + 1);
        }
#ifdef DSA_OWNER_HEADS
        // Publish every user's KV on every rank for subsequent batch
        // changes and prefix reuse. Only the owner needs the full page table.
        if (id && id < 4) {
            const auto user = (((rank + id) % 4) * rounds(batch) + t) * GROUPS + group;
            const auto other = words(scratch)[user];
            if (static_cast<int32_t>(other) >= 0) {
                const auto page = other / block;
                noc_async_read(table.get_noc_addr(user) + (page / 16) * 64, scratch + 192, 64);
                noc_async_read_barrier();
                invalidate_l1_cache();
                publish_cache(user, words(scratch + 192)[page % 16] * block + other % block);
            }
        }
#elif defined(QUERY_GROUP)
        // Leaders and readers use identical CB addresses. There is exactly
        // one round and no reuse of these three buffers after consumption.
        const auto source = id == leader ? bx : peer(leader);
        if (!overlap) {
            if (active) {
                noc_async_read(at(source, id == leader ? get_arg_val<uint32_t>(67) : query), query, 2048);
            } else {
                zero(query, 2048);
            }
        }
#ifndef NEMO_INDEX_LEAD
        if (count > TOPK) {
            const auto iq = get_write_ptr(IQ_RM);
            noc_async_read(at(source, id == leader ? get_arg_val<uint32_t>(72) : info + 64), info + 64, 32);
            for (uint32_t h = 0; h < 4; ++h) {
                const auto src = id == leader ? get_arg_val<uint32_t>(70) + h * 256 : iq + h * 1024;
                noc_async_read(at(source, src), iq + h * 1024, 256);
            }
        }
#endif
        noc_async_read_barrier();
        if (id == leader && QUERY_GROUP > 1) {
            for (uint32_t i = 1; i < QUERY_GROUP; ++i) {
                signal(peer(id + i), 4);
            }
            noc_async_atomic_barrier();
        }
#else
        if (active) {
            noc_async_read(at(bx, get_arg_val<uint32_t>(67) + b * stride), query, 2048);
        } else {
            zero(query, 2048);
        }
#endif
#ifndef QUERY_GROUP
        cb_reserve_back(INFO, 1);
        const auto info = get_write_ptr(INFO);
#endif
#ifdef NEMO_INDEX_LEAD
        if (!overlap) {
            words(info)[0] = count;
        }
#else
        words(info)[0] = count;
#endif
#ifdef OWNER_INDEX
        words(info)[3] = b;
#endif
        uint32_t origin = 0;
        uint32_t span = count;
#ifdef TP_INDEX
        if (count >= TP_MINIMUM) {
            origin = boundary(count, rank);
            span = boundary(count, rank + 1) - origin;
        }
        words(info)[1] = origin;
        words(info)[2] = span;
#endif
        uint32_t selected = 0;
#if defined(NEMO_KEY_VC) || (defined(NEMO_LOG_KEY_VC) && !defined(NEMO_INDEX_LEAD))
        static_assert(noc_mode == DM_DEDICATED_NOC && batch == 1 && N == 64);
        auto read_control = []() { return NOC_CMD_BUF_READ_REG(noc_index, read_cmd_buf, NOC_CTRL); };
        const auto before_keys = read_control();
#ifdef NEMO_KEY_VC
        if (local && count > TOPK) {
            constexpr uint32_t mode = NEMO_KEY_VC;
            const uint32_t vc = mode < 4 ? mode : (mode == 4 ? id : id / 8) & 3;
            noc_async_read_one_packet_set_state<true>(keys.get_noc_addr(0), 1024, vc);
        }
#endif
#ifdef NEMO_LOG_KEY_VC
        // INFO words 0..3 carry the active span and 16..17 the IQ weights.
        words(info)[7] =
            0x5a000000 | (noc_index << 8) | (((before_keys >> 13) & 3) << 4) | ((read_control() >> 13) & 3);
#endif
#endif
        if (local && count > TOPK) {
#ifndef NEMO_INDEX_LEAD
#ifdef QUERY_GROUP
            cb_push_back(INFO, 1);
#else
            cb_reserve_back(IQ_RM, 4);
            const auto iq = get_write_ptr(IQ_RM);
            zero(iq, 8192);
            noc_async_read(at(bx, get_arg_val<uint32_t>(72) + b * stride), info + 64, 32);
            noc_async_read_barrier();
            cb_push_back(INFO, 1);
            // Head h goes to tile row 4*h. Four SFPU registers can then read
            // all four dots for the same 16 keys, without permuting lanes.
            for (uint32_t h = 0; h < 4; ++h) {
                noc_async_read(at(bx, get_arg_val<uint32_t>(70) + b * stride + h * 256), iq + h * 1024, 256);
            }
            noc_async_read_barrier();
#endif
            cb_push_back(IQ_RM, 4);
#endif
            const auto begin = origin + stripe_start(span, id) + early_pages * 32;
            const auto end = origin + stripe_start(span, id + 1);
#ifdef TAGGED_INDEX
            // Each 8 KiB slot has one tag. Reserve space for the outstanding
            // request as well as the new one before publishing the oldest.
            reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
            const auto key_base = get_write_ptr(IK_RM);
            uint32_t previous = 0;
            auto publish = [&]() {
                noc_async_read_barrier_with_trid(previous);
                cb_push_back(IK_RM, 4);
            };
#endif
            uint32_t i = begin;
#ifdef NEMO_KEY_WAVE
            // The physical order of pages need not be contiguous. Each
            // wave uses one half of CB39. Keep the final partial page
            // (including its padded score tile) on the ordinary path.
            constexpr uint32_t wave = NEMO_KEY_WAVE;
            static_assert(N == 64 && batch == 1 && block == 32 && (wave == 2 || wave == 4));
            for (; i + 32 * wave <= end && i + 32 * wave <= count; i += 32 * wave) {
                cb_reserve_back(IK_RM, 4 * wave);
                const auto dst = get_write_ptr(IK_RM);
                for (uint32_t j = 0; j < wave; ++j) {
                    key_bursts::read(keys, physical(i + j * 32), dst + j * 8192, id);
                }
                noc_async_read_barrier();
                cb_push_back(IK_RM, 4 * wave);
            }
#endif
            for (; i < end; i += 32) {
#ifdef TAGGED_INDEX
                cb_reserve_back(IK_RM, previous ? 8 : 4);
                const auto page = ((i - begin) / 32) % 4;
                const auto dst = key_base + page * 8192;
                noc_async_read_set_trid(1 + page);
#else
                cb_reserve_back(IK_RM, 4);
                const auto dst = get_write_ptr(IK_RM);
#endif
                const auto n = i + 32 <= count ? 32 : count - i;
#ifdef TILED_INDEX_CACHE
                index_cache::read_page(keys, physical(i), n, dst, id);
#else
#ifdef PACKED_INDEX
                static_assert(NUM_DRAM_BANKS == 8 && block % 32 == 0);
                if (n == 32) {
                    const auto index = physical(i);
                    key_bursts::read(keys, index, dst, id);
                } else
#endif
                {
                    for (uint32_t j = 0; j < n; ++j) {
                        noc_async_read(keys.get_noc_addr(key_bursts::slot(physical(i + j))), dst + j * 256, 256);
                    }
                }
                zero(dst + n * 256, (32 - n) * 256);
#endif
#ifdef TAGGED_INDEX
                noc_async_read_set_trid(0);
                if (previous) {
                    publish();
                }
                previous = 1 + page;
#else
                noc_async_read_barrier();
                cb_push_back(IK_RM, 4);
#endif
            }
#ifdef TAGGED_INDEX
            if (previous) {
                publish();
            }
#endif
#ifdef NEMO_KEY_VC
            // All index-key reads completed. Leave the incoming channel
            // unchanged for the sparse gather and the following layer.
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            NOC_CMD_BUF_WRITE_REG(noc_index, read_cmd_buf, NOC_CTRL, before_keys);
#endif
#ifdef NEMO_EARLY_INDEX
            // Selection runs on BRISC. While it handles the last
            // score tiles, fetch Q and publish the current cache row.
            if (!id) {
#ifdef NEMO_INDEX_LEAD
                wait_for(3, 29);
#else
                wait_for(3, 15);
#endif
                const auto tmp = scratch + 256;
                noc_async_read(at(bx, get_arg_val<uint32_t>(68)), tmp, 512);
                noc_async_read(at(bx, get_arg_val<uint32_t>(69)), tmp + 512, 512);
                noc_async_read(at(bx, get_arg_val<uint32_t>(67)), query, 2048);
                noc_async_read_barrier();
                noc_async_write(tmp, cache.get_noc_addr(physical(absolute)), 1024);
                noc_async_write_barrier();
                for (uint32_t worker = QUERY_GROUP; worker < N; worker += QUERY_GROUP) {
                    signal(peer(worker), 4);
                }
                noc_async_atomic_barrier();
            } else {
                wait_for(4, 2);
                noc_async_read(at(source, id == leader ? get_arg_val<uint32_t>(67) : query), query, 2048);
                noc_async_read_barrier();
            }
            if (id == leader) {
                for (uint32_t i = 1; i < QUERY_GROUP; ++i) {
                    signal(peer(id + i), 4);
                }
                noc_async_atomic_barrier();
            }
#endif
#ifdef NEMO_DSA_W2_GATE
            static_assert(batch == 1 && GROUPS == 1 && QUERY_GROUP == 8);
            // The last key read has retired. Overlap the W2 reads with
            // local selection and attention, before waiting for IDs.
            release_down(id);
#endif
#ifdef NEMO_DSA_DIRECT_TILES
            // The query barrier below retires these reads before KV.
            expert(0, prefix);
#endif
#ifdef NEMO_DSA_WAVES
            // All index page reads have retired on this worker.
            signal(relay, 8);
            noc_async_atomic_barrier();
#endif
#ifdef NEMO_BATCH_W2_GATE
            // Retire all local key reads before releasing W2. No
            // dependency on histogram refinement or selected KV.
            release_weight();
#endif
            cb_wait_front(SELECTED, 1);
            invalidate_l1_cache();
            selected = get_read_ptr(SELECTED);
        } else {
#ifdef NEMO_DSA_W2_GATE
            // Dense and inactive lanes have no score loop.
            release_down(id);
#endif
#ifdef NEMO_BATCH_W2_GATE
            release_weight();
#endif
            cb_push_back(INFO, 1);
        }
#ifdef DSA_OWNER_HEADS
        if (id == t) {
            // Each round uses a different inbox. Remote packets can arrive
            // out of order without releasing an incomplete query.
            wait_for(TP_ARRIVED, 4);
            for (uint32_t i = 0; i < N; ++i) {
                if (i != t) {
                    signal(peer(i), 4);
                }
            }
            noc_async_atomic_barrier();
        } else {
            // At B8, leader zero receives only the second round's Q-ready.
            wait_for(4, id ? 2 * t + 2 : 1);
        }
        if (active) {
            noc_async_read(at(peer(t), get_write_ptr(TP_BUFFER)), query, 8192);
        } else {
            zero(query, 8192);
        }
#elif defined(OWNER_INDEX)
        const auto packet = get_write_ptr(TP_BUFFER) + wave * ROWS * 4;
        if (sparse_batch && local) {
            if (count > TOPK) {
                noc_async_read(get_noc_addr(selected), packet, ROWS * 4);
            } else {
                zero(packet, ROWS * 4);
            }
            noc_async_read_barrier();
            signal(get_arg_val<uint32_t>(78), TP_READY);
            noc_async_atomic_barrier();
        } else if (sparse_batch) {
            // Drain every inbound packet even for padded lanes, so that
            // no remote writes can outlive their worker's program.
            if (t == 1) {
                wait_for(TP_ARRIVED, 3);
                invalidate_l1_cache();
            }
            selected = packet;
        }
#endif
        if (count > TOPK) {
            if (const auto addr = get_arg_val<uint32_t>(77)) {
                // Optional device-check trace. Same interleaved layout as pos.
                const auto debug = TensorAccessor(pa, addr, 8192);
                noc_async_write(selected, debug.get_noc_addr(b) + id * ROWS * 4, ROWS * 4);
                noc_async_write_barrier();
            }
        }
        noc_async_read_barrier();
        cb_push_back(Q_RM, 8);
        for (uint32_t lane = 0; lane < GROUPS; ++lane) {
            const uint32_t start = id * ROWS + lane * 32;
            const uint32_t valid = count <= start ? 0 : (count >= start + 32 ? 32 : count - start);
            auto selected_slot = [&](uint32_t i) {
                const auto token = count > TOPK ? words(selected)[lane * 32 + i] : start + i;
                return physical(token);
            };
#ifdef BFP8_CACHE
            packed_kv::gather<512>(cache, selected_slot, valid);
#else
            cb_reserve_back(KV_RM, 16);
            const auto base = get_write_ptr(KV_RM);
            for (uint32_t i = 0; i < valid; ++i) {
                noc_async_read(cache.get_noc_addr(selected_slot(i)), base + i * 1024, 1024);
            }
            zero(base + valid * 1024, (32 - valid) * 1024);
            noc_async_read_barrier();
            cb_push_back(KV_RM, 16);
#endif
        }
        if (local && count > TOPK) {
            cb_pop_front(SELECTED, 1);
#ifdef NEMO_DSA_WAVES
            // Release the suffix after the gathered KV rows are in L1.
            signal(relay, 9);
            noc_async_atomic_barrier();
#endif
        }
#ifdef NEMO_BATCH_DUPLEX
        wait_for(4, 3);
        scatter_heads<false, 8>(id);
        advance_duplex(4);
        wait_for(4, 5);
        scatter_heads<true, 8>(id);
        advance_duplex(6);
#endif
#ifdef NEMO_DSA_DIRECT_TILES
        // Dense and inactive positions have no selector interval.
        if (expert(local && count > TOPK ? prefix : 0, 80)) {
            noc_async_read_barrier();
        }
#endif
    }
}
