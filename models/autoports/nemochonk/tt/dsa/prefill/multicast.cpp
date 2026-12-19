// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"
#ifdef DSA_OUT_ARGS
#include "overlay/activation.hpp"
#endif
#ifdef RING_PAIRS
#include "ring.hpp"
#ifdef RELAY_RING
#include "relay.hpp"
#ifdef NEMO_SPLIT_FEED
#include "split_feed.hpp"
#endif
#ifdef NEMO_CHAIN_RELAY
#include "chain.hpp"
#endif
#endif
#ifdef DUAL_RING
#include "dual_ring.hpp"
#endif
#endif
#ifdef MULTICAST_TILES
#include "ckernel.h"
#include "ckernel_defs.h"
#endif

// Each stream sends pairs of 32-key pages to a single index shard. Its
// consumers use the normal read path on both edges of the shared range.
void kernel_main() {
    using namespace pf;
    static_assert(PACKED_KEYS);
    constexpr uint32_t block = get_compile_time_arg_val(5);
    const auto stream = get_arg_val<uint32_t>(0);
    const auto shard = stream % SHARDS;
#ifdef RING_SECOND
    constexpr bool other = true;
#else
    const bool other = stream >= SHARDS;
#endif
    const auto pos = TensorAccessor(pa, get_arg_val<uint32_t>(1), POS_BYTES);
    const auto table = TensorAccessor(ta, get_arg_val<uint32_t>(2), TABLE_BYTES);
#ifndef SHARED_TILES
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(3), 256);
#endif
    const auto offset = get_arg_val<uint32_t>(4);
    const auto packets = get_arg_val<uint32_t>(5);
    [[maybe_unused]] auto send = [&](uint32_t src_addr, uint32_t dst_addr, bool signal, uint32_t bytes = PAIR_BYTES) {
        for (uint32_t j = 0; j < packets; ++j) {
            const auto first = get_arg_val<uint32_t>(6 + 3 * j);
            const auto last = get_arg_val<uint32_t>(7 + 3 * j);
            const auto n = get_arg_val<uint32_t>(8 + 3 * j);
            if (n == 1) {
                noc_async_write(src_addr, get_noc_addr(first >> 16, first & 65535, dst_addr), signal ? 4 : bytes);
                continue;
            }
            const auto a = noc_index == 0 ? first : last;
            const auto b = noc_index == 0 ? last : first;
            const auto dst = get_noc_multicast_addr(a >> 16, a & 65535, b >> 16, b & 65535, dst_addr);
            if (signal) {
                noc_semaphore_set_multicast(src_addr, dst, n);
            } else {
                noc_async_write_multicast(src_addr, dst, bytes, n);
            }
        }
    };
    const auto meta = get_write_ptr(INFO);
    const auto pt = get_write_ptr(TEMP) + 8192;
    if (!other) {
        noc_async_read(pos.get_noc_addr(0), meta, POS_BYTES);
        noc_async_read_barrier();
        invalidate_l1_cache();
#ifdef DYNAMIC_ROWS
        const uint32_t count = words(meta)[2];
        words(meta)[2] = count > offset ? count - offset : 0;
#endif
        const auto start = words(meta)[0] + offset;
        const auto table_keys = shared_stream(start, valid_rows(meta), shard);
        if (table_keys.size()) {
            // The pilot can reference later shards than this loader.
            // Its shared interior always ends before the current window.
#ifdef RING_PAIRS
            // Readers will restore their entire page table from here.
            const auto limit = start + valid_rows(meta);
#else
            const auto limit = table_keys.width ? start : table_keys.hi;
#endif
            const auto bytes = (((limit - 1) / block + 1) * 4 + 63) & ~63u;
            noc_async_read(table.get_noc_addr(0), pt, bytes < TABLE_BYTES ? bytes : TABLE_BYTES);
            noc_async_read_barrier();
        }
#if defined(MULTICAST_QUARTERS) || defined(SHARED_TILES)
        noc_semaphore_set(words(get_semaphore(METADATA_READY)), 1);
#endif
    } else {
        noc_semaphore_wait(words(get_semaphore(METADATA_READY)), 1);
    }
    invalidate_l1_cache();
    const auto start = words(meta)[0] + offset;
    const auto stream_keys = shared_stream(start, valid_rows(meta), shard);
    const auto count_pairs = stream_keys.size() / 64;
#if defined(MULTICAST_TILES) && !defined(RING_SECOND)
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, count_pairs);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, count_pairs);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, count_pairs);
#endif
#ifdef DSA_GATE_SIX
    static_assert(READERS == 16 && REGISTER == DSA_GATE_SIX);
    auto release = [&]() {
        const auto xy = get_arg_val<uint32_t>(6 + 3 * packets + READERS);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(REGISTER)), 1);
        noc_async_atomic_barrier();
    };
    // No registration occurs on an empty stream. A short scan without
    // the full pilot benefits from starting both projections immediately.
#ifdef DSA_OUT_ARGS
    auto finish_projection = [&]() {
        // No projection data reaches the tilizer before this signal.
        // The final registration has released both staging buffers.
        noc_semaphore_set(words(get_semaphore(METADATA_READY)), 2);
        constexpr auto wide = TensorAccessorArgs<DSA_OUT_ARGS>();
        side::transfer<32, 4, 6144, 48, 51>(ya, wide, 6 + 3 * packets + READERS + 1 + 6);
    };
#endif
#ifdef DSA_TAIL_SIX
    const bool defer = relay::blocks(2 * count_pairs) > DSA_TAIL_SIX;
#else
    const bool defer = count_pairs && start >= 262144;
#endif
    if (!defer) {
        release();
    }
#endif
    // No final pair exists on an empty or partial window.
    if (count_pairs == 0) {
#ifdef DSA_OUT_ARGS
        finish_projection();
#endif
        return;
    }
#ifdef RING_PAIRS
#ifdef DUAL_RING
    const auto source = TensorAccessor(ia, get_arg_val<uint32_t>(3), 256);
#ifdef RING_SECOND
    constexpr bool odd = true;
#else
    constexpr bool odd = false;
#endif
    ring::alternate<odd>(count_pairs, shard, stream_keys, source, pt, send);
#else
    noc_semaphore_wait(words(get_semaphore(REGISTER)), READERS);
#if defined(DSA_GATE_SIX) && !defined(DSA_TAIL_SIX)
    if (defer) {
        release();
    }
#endif
#ifdef RELAY_RING
#ifdef NEMO_CHAIN_RELAY
    chain::publish(2 * count_pairs, 6 + 3 * packets);
#elif defined(NEMO_SPLIT_FEED)
    const auto ik = TensorAccessor(ia, get_arg_val<uint32_t>(3), 256);
    static_assert(ia.is_dram && !ia.is_sharded);
    const split_feed::Plan plan(shard, 2 * count_pairs);
    auto feed = [&](uint32_t group, bool commit) {
        if (group >= plan.blocks) {
            return;
        }
        constexpr auto tiles = split_feed::WIDTH * 4;
        if (commit) {
            noc_async_read_barrier();
            cb_push_back(split_feed::SIDE, tiles);
            return;
        }
        cb_reserve_back(split_feed::SIDE, tiles);
        const auto base = get_write_ptr(split_feed::SIDE);
        for (uint32_t i = 0; i < split_feed::WIDTH; ++i) {
            const auto logical = stream_keys.logical(32 * (plan.secondary(group) + i));
            const auto index = words(pt)[logical / block] * block + logical % block;
            for (uint32_t j = 0; j < 8; ++j) {
                const auto bank = (shard + j) & 7;
                noc_async_read_one_packet(ik.get_noc_addr(index + bank), base + i * relay::PAGE + bank * 1024, 1024);
            }
        }
    };
    relay::publish(2 * count_pairs, 6 + 3 * packets, send, feed);
#else
    relay::publish(2 * count_pairs, 6 + 3 * packets, send);
#endif
#ifdef DSA_OUT_ARGS
    finish_projection();
#endif
#else
    ring::publish(count_pairs, send);
#endif
#endif
#else
    const auto target = get_write_ptr(SUMS);
#ifndef MULTICAST_TILES
    const auto base = target + other * PAIR_BYTES;
    // A loader can serve two independent streams. Use the upper
    // 32 KiB of the existing 64 KiB allocation for both lookaheads.
    auto source = [&]([[maybe_unused]] uint32_t pair) {
#ifdef OVERLAP_LOADER
        return base + (pair & 1u) * (2 * PAIR_BYTES);
#else
        return base;
#endif
    };
#endif
    // Each source has a separate signal word, both aligned like ARRIVED.
    const auto ready = get_semaphore(other ? 3 : ARRIVED);
    const auto arrived = get_semaphore(ARRIVED);
    noc_semaphore_wait(words(get_semaphore(registered(other))), READERS);
#ifndef SHARED_TILES
    auto load = [&](uint32_t pair) {
#ifdef MULTICAST_TILES
        cb_reserve_back(SOURCE_RM, 8);
        const auto dst = get_write_ptr(SOURCE_RM);
#else
        const auto dst = source(pair);
#endif
        for (uint32_t page = 0; page < 2; ++page) {
            const auto logical = stream_keys.logical(pair * 64 + page * 32);
            const auto index = words(pt)[logical / block] * block + logical % block;
            for (uint32_t i = 0; i < 8; ++i) {
                const auto bank = (i + shard) & 7;
                noc_async_read(ik.get_noc_addr(index + bank), dst + page * 8192 + bank * 1024, 1024);
            }
        }
#ifndef OVERLAP_LOADER
        noc_async_read_barrier();
#endif
#ifdef MULTICAST_TILES
        cb_push_back(SOURCE_RM, 8);
#endif
    };
#endif
    auto publish = [&](uint32_t pair) {
        const auto slot = pair % PAIRS;
#ifdef MULTICAST_TILES
        cb_wait_front(SOURCE_TILES, 8);
        const auto src = get_read_ptr(SOURCE_TILES);
#else
        const auto src = source(pair);
#endif
        // Count acknowledgements separately per slot. A fast consumer
        // releasing slot 1 cannot mask a missing release of slot 0.
        if (pair >= PAIRS) {
            const auto credits = words(get_semaphore(credit_base(other) + slot));
#ifdef DETACH_AT
            // The next larger field always exceeds a pending wait.
            // Re-evaluate after any change in the number of readers.
            invalidate_l1_cache();
            for (;;) {
                const auto state = credits[0];
                const auto next = credit_goal(state, pair / PAIRS);
                if (state >= next) {
                    break;
                }
                noc_semaphore_wait_min(credits, next);
            }
#else
            noc_semaphore_wait(credits, (pair / PAIRS) * READERS);
#endif
        }
        send(src, target + pair_offset(slot), false);
        noc_async_write_barrier();
#ifdef MULTICAST_TILES
        cb_pop_front(SOURCE_TILES, 8);
#endif
        noc_semaphore_set(words(ready), pair + 1);
        send(ready, arrived, true);
#ifdef PIPELINE_READY
        // Both multicast signals and singleton writes are nonposted. Their
        // source is a separate word, untouched by load() or credit waits.
        // The next payload barrier drains them before this word is reused
        // or the next signal issued. Keep the drain here for the last pair.
        if (pair + 1 == count_pairs) {
            noc_async_write_barrier();
        }
#else
        noc_async_write_barrier();
#endif
    };
#ifdef SHARED_TILES
    // The feeder and tilizer operate independently. Each staged pair
    // remains live through the payload barrier in publish().
    for (uint32_t pair = 0; pair < count_pairs; ++pair) {
        publish(pair);
    }
#elif defined(OVERLAP_LOADER)
    // lo < hi guarantees at least one complete pair. Only one DRAM
    // read group is live, and publish drains both outgoing writes
    // before the next iteration can reuse this source slot.
    load(0);
    for (uint32_t pair = 0; pair < count_pairs; ++pair) {
        noc_async_read_barrier();
        if (pair + 1 < count_pairs) {
            load(pair + 1);
        }
        publish(pair);
    }
#else
    for (uint32_t pair = 0; pair < count_pairs; ++pair) {
        load(pair);
#ifdef MULTICAST_TILES
        // Give TRISC the following pair before publishing this one.
        if (pair) {
            publish(pair - 1);
        }
#else
        publish(pair);
#endif
    }
#ifdef MULTICAST_TILES
    publish(count_pairs - 1);
#endif
#endif
#endif
}
