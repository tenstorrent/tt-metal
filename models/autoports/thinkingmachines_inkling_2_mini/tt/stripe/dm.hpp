// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../controller/dm.hpp"
#if defined(INK_STRIPE_PLANES) && defined(INK_WIDE_PIPE) && defined(INK_SHARED_COEFF) && defined(INK_STRIPE_REUSE) && \
    defined(INK_STRIPE_VECTOR)
#define INK_TILED_PRODUCTS
#include "plane.hpp"
#endif

#if defined(INK_CTRL_FACES) && defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
#include "fragments.hpp"
#endif

namespace ink::stripe {
inline void stamp(unsigned index) {
#ifdef INK_STRIPE_COUNTERS
    auto ticks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(39).get_write_ptr());
    ticks[index] = get_timestamp_32b();
#elif defined(INK_STRIPE_PROFILE) && defined(INK_PROFILE)
    // CB42 leaves words 654..767 between decoder and expert marks.
    auto ticks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(42).get_write_ptr());
    ticks[ticks[671] + index] = get_timestamp_32b();
#endif
}
#if defined(INK_STRIPE_TREE) && defined(INK_STRIPE_LINE_CAST)
// Consecutive coordinates on a physical row can receive one multicast.
// Split at every column or row gap. A one-worker run uses a unicast.
static __attribute__((noinline)) void send_lines(
    control::Group group, unsigned local, uint32_t src, uint32_t dst, uint32_t bytes) {
    for (unsigned begin = 0; begin < 24;) {
        const auto xy = group.coord(begin);
        unsigned n = 1;
        while (begin + n < 24 && group.coord(begin + n) == xy + n) {
            ++n;
        }
        const auto x = xy & 255;
        const auto y = xy >> 8;
        if (n == 1) {
            noc_async_write_one_packet(src, get_noc_addr(x, y, dst), bytes);
        } else {
            const auto end = x + n - 1;
            const auto address = get_noc_multicast_addr(noc_index ? end : x, y, noc_index ? x : end, y, dst);
            if (local >= begin && local < begin + n) {
                noc_async_write_multicast_loopback_src(src, address, bytes, n);
            } else {
                noc_async_write_multicast(src, address, bytes, n);
            }
        }
        begin += n;
    }
}
#endif
#ifdef INK_STRIPE_TREE
// Four group leaders each receive one signal per producer. A leader
// releases its five remaining participants after all writes retire.
// Use one semaphore for both levels, with disjoint destination sets.
inline void ready(control::Group group, unsigned local, unsigned sem, unsigned producers) {
    if (local < producers) {
        group.notify(4, sem);
    }
    if (local < 4) {
        group.await(sem, producers);
#pragma GCC unroll 5
        for (unsigned peer = local + 4; peer < 24; peer += 4) {
            auto xy = group.coord(peer);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(sem)), 1);
        }
        noc_async_atomic_barrier();
    } else {
        group.await(sem, 1);
    }
}
#endif
inline void exchange(
    control::Group group,
    unsigned local,
    unsigned sem,
    DataflowBuffer& dest,
    unsigned size,
    unsigned count,
    unsigned phase) {
    DataflowBuffer scratch(8);
    dest.reserve_back(size);
    scratch.wait_front(1);
    stamp(phase);
#ifdef INK_STRIPE_TREE
    const auto src = scratch.get_read_ptr();
    const auto dst = dest.get_write_ptr() + local * 64 * count;
#ifdef INK_STRIPE_LINE_CAST
    send_lines(group, local, src, dst, 64 * count);
#else
    unsigned peer = local;
#pragma GCC unroll 4
    for (unsigned p = 0; p < 24; ++p) {
        auto xy = group.coord(peer);
        noc_async_write_one_packet(src, get_noc_addr(xy & 255, xy >> 8, dst), 64 * count);
        if (++peer == 24) {
            peer = 0;
        }
    }
#endif
    ready(group, local, sem, 24);
    scratch.pop_front(1);
#else
    for (unsigned p = 0; p < 24; ++p) {
        group.send(scratch, 0, p, dest.get_write_ptr() + local * 64 * count, 64 * count);
    }
    group.notify(24, sem);
    scratch.pop_front(1);
    group.await(sem, 24);
#endif
    dest.push_back(size);
    stamp(phase + 1);
}
#ifdef INK_STRIPE_VECTOR
inline void distribute(control::Group group, unsigned local, unsigned count, DataflowBuffer& gather) {
    const Noc noc;
    DataflowBuffer scratch(8);
    gather.reserve_back(8);
    scratch.wait_front(1);
    stamp(2);
    for (unsigned p = 0; p < count; ++p) {
        group.send(scratch, p * 64, p, gather.get_write_ptr() + local * 64, 64);
    }
    group.notify(count, 5);
    scratch.pop_front(1);
    if (local < count) {
        group.await(5, 24);
    }
    gather.push_back(8);
    stamp(3);

    gather.reserve_back(8);
#if defined(INK_STRIPE_TREE) && defined(INK_STRIPE_LINE_CAST)
    if (local < count) {
        scratch.wait_front(1);
        send_lines(group, local, scratch.get_read_ptr(), gather.get_write_ptr() + 2048 + local * 64, 64);
    }
    ready(group, local, 7, count);
    if (local < count) {
        scratch.pop_front(1);
    }
#else
    if (local < count) {
        scratch.wait_front(1);
        for (unsigned p = 0; p < 24; ++p) {
            group.send(scratch, 0, p, gather.get_write_ptr() + 2048 + local * 64, 64);
        }
        group.notify(24, 7);
        scratch.pop_front(1);
    }
    group.await(7, count);
#endif
    gather.push_back(8);
}
#endif
#if defined(INK_STRIPE_FETCH_ROWS) && defined(INK_NARROW_WRITER)
#ifndef INK_STRIPE_ROWS
#error "QKV state sharing needs disjoint MLP groups"
#endif
// Each QKV branch reads every third row. On each half the three producers
// write different rows into CB6 before the matching push to PACK. Stripe slots
// 7..9 are branch parameters and do not take part in the exchange.
inline void relay_rows(
    unsigned local, unsigned branch, unsigned group_arg, unsigned base, unsigned first, unsigned end) {
    const Noc noc;
    control::Group all{group_arg - branch * 24};
    const auto left = all.coord(((branch + 1) % 3) * 24 + local);
    const auto right = all.coord(((branch + 2) % 3) * 24 + local);
    for (unsigned r = first; r < end; ++r) {
        if (r % 3 != branch) {
            continue;
        }
        const auto addr = base + r * 3840;
        noc_async_write<2688>(addr, get_noc_addr(left & 255, left >> 8, addr), 2688);
        noc_async_write<2688>(addr, get_noc_addr(right & 255, right >> 8, addr), 2688);
    }
    // A QKV reader can already be observing the attention epochs on
    // semaphore 2. Use 7 for the second half. Its next release is from
    // the coefficient owners after products from every worker arrived.
    const unsigned sem = first == 0 ? 1 : 7;
    noc.async_write_barrier();
    Semaphore<>(sem).up(noc, left & 255, left >> 8, 1);
    Semaphore<>(sem).up(noc, right & 255, right >> 8, 1);
    noc.async_atomic_barrier();
    all.await(sem, 2);
}
#endif

template <bool Separate = false, typename States, typename Params>
inline void fetch(
    unsigned local,
    unsigned blocks,
    bool controlled,
    unsigned branch,
    const States& states,
    const Params& params,
    unsigned count,
    bool retain = false,
    unsigned first_row = 0,
    [[maybe_unused]] unsigned group_arg = 0) {
    const Noc noc;
    DataflowBuffer in(6);
#if defined(INK_STRIPE_PIPE) && defined(INK_NARROW_WRITER)
    const bool pipe = count == 16 && blocks > 1;
#else
    constexpr bool pipe = false;
#endif
#if defined(INK_STRIPE_FETCH_ROWS) && defined(INK_NARROW_WRITER)
    const bool relay = count == 16 && controlled && !retain;
#else
    constexpr bool relay = false;
#endif
    in.reserve_back(pipe ? 5 : 11);
    auto base = in.get_write_ptr();
#ifdef INK_TILED_PRODUCTS
    if constexpr (Separate) {
        if (plane::active(count, blocks)) {
            for (unsigned r = 0; r < count; ++r) {
                for (unsigned b = 0; b < blocks + (controlled ? 2u : 0u); ++b) {
                    unsigned index = b < blocks ? b : 5 + b - blocks;
#pragma GCC unroll 6
                    for (unsigned j = 0; j < 6; ++j) {
                        states.read(b, r, base + plane::state(index, r, j), local * 384 + j * 64, 64);
                    }
                }
            }
            unsigned page = controlled ? branch * 3 : branch * 2;
            for (unsigned z = 0; z < (controlled ? 2u : 1u); ++z) {
                for (unsigned j = 0; j < 6; ++j) {
                    auto src = params.get_noc_addr(page + z, local * 384 + j * 64);
#pragma GCC unroll 4
                    for (unsigned r = 0; r < 4; ++r) {
                        noc_async_read(src, base + plane::query(z, r, j), 64);
                    }
                }
            }
            noc_async_read(params.get_noc_addr(page + (controlled ? 2 : 1), local * 384), base + plane::gamma, 384);
            noc.async_read_barrier();
            in.push_back(11);
            return;
        }
    }
#endif
#if defined(INK_STRIPE_SHARE) && defined(INK_NARROW_WRITER)
    // Each QKV worker is responsible for one third of the state reads.
    // The parameters belong to each branch separately.
    const bool share = count == 1 && !retain && controlled && branch < 3;
#else
    constexpr bool share = false;
#endif
    for (unsigned r = first_row; r < first_row + count; ++r) {
        if (pipe && r == 8) {
            // First eight rows are now ready for local dot products.
            // The full 5+6-page bank still retires in one pop.
            noc.async_read_barrier();
#if defined(INK_STRIPE_FETCH_ROWS) && defined(INK_NARROW_WRITER)
            if (relay) {
                relay_rows(local, branch, group_arg, base, 0, 8);
            }
#endif
            in.push_back(5);
            in.reserve_back(6);
        }
        const unsigned limit = relay && r % 3 != branch ? 0 : blocks + (controlled ? 2u : 0u);
        for (unsigned b = share ? branch : 0; b < limit; b += share ? 3 : 1) {
#ifdef INK_KEEP_STRIPES
            // The narrow front uses a single 11-page bank. It reads
            // states 0..4 and prior states 5..6 without modifying them.
            // After TP, only the last current state is new for the MLP.
            if (retain && b + 1 != blocks) {
                continue;
            }
#endif
            auto dst = base + r * 3840 + (b < blocks ? b : 5 + b - blocks) * 384;
            if constexpr (Separate) {
                states.read(b, r, dst, local * 384, 384);
            } else {
                noc_async_read(states.get_noc_addr(b * count + r, local * 384), dst, 384);
            }
        }
#ifdef INK_SHARED_COEFF
        if (r != first_row) {
            continue;
        }
#endif
        for (unsigned k = 0; k < 3; ++k) {
            if (!controlled && k == 1) {
                continue;
            }
            auto page = controlled ? branch * 3 + k : branch * 2 + k / 2;
            noc_async_read(params.get_noc_addr(page, local * 384), base + r * 3840 + (7 + k) * 384, 384);
        }
    }
    noc.async_read_barrier();
#if defined(INK_STRIPE_SHARE) && defined(INK_NARROW_WRITER)
    if (share) {
        // All branches write disjoint slots of CB6. Semaphore 1 is unused
        // until all 72 workers are ready for the front release.
        control::Group all{group_arg - branch * 24};
        auto left = all.coord(((branch + 1) % 3) * 24 + local);
        auto right = all.coord(((branch + 2) % 3) * 24 + local);
        for (unsigned b = branch; b < blocks + 2; b += 3) {
            auto addr = in.get_write_ptr() + (b < blocks ? b : 5 + b - blocks) * 384;
            noc_async_write<384>(addr, get_noc_addr(left & 255, left >> 8, addr), 384);
            noc_async_write<384>(addr, get_noc_addr(right & 255, right >> 8, addr), 384);
        }
        noc.async_write_barrier();
        Semaphore<>(1).up(noc, left & 255, left >> 8, 1);
        Semaphore<>(1).up(noc, right & 255, right >> 8, 1);
        noc.async_atomic_barrier();
        all.await(1, 2);
    }
#endif
#if defined(INK_STRIPE_FETCH_ROWS) && defined(INK_NARROW_WRITER)
    if (relay) {
        relay_rows(local, branch, group_arg, base, pipe ? 8 : 0, 16);
    }
#endif
    in.push_back(pipe ? 6 : 11);
}

#if defined(INK_CTRL_FACES) && defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
static __attribute__((noinline)) void share_fragments(
    control::Group group, unsigned local, DataflowBuffer& gather, DataflowBuffer& down, DataflowBuffer& scratch) {
    // With 16 producers, the two partial sums occupy disjoint
    // 4096-byte regions. Both expire before the resolved tiles.
    static_assert(control::down_workers * fragment::bytes <= fragment::result);
    if (local < control::down_workers) {
        const auto target = gather.get_write_ptr() + (local / 2) * 2 * fragment::bytes;
        for (unsigned owner = local & 1; owner < fragment::owners; owner += 2) {
            const auto offset = (owner >> 1 & 1) * 1024 + (owner >> 2) * fragment::bytes;
            group.send(down, offset, owner, target, fragment::bytes);
            group.send(down, 2048 + offset, owner, target + fragment::bytes, fragment::bytes);
        }
        noc_async_write_barrier();
        for (unsigned owner = local & 1; owner < fragment::owners; owner += 2) {
            const auto xy = group.coord(owner);
            noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, get_semaphore(7)), 1);
        }
        noc_async_atomic_barrier();
        down.pop_front(1);
    }
    if (local < fragment::owners) {
        group.await(7, control::down_workers / 2);
    }
    gather.push_back(8);
    gather.reserve_back(8);
    if (local < fragment::owners) {
        scratch.wait_front(1);
        const auto src = scratch.get_read_ptr();
        const auto dst = gather.get_write_ptr() + fragment::result + fragment::first(local);
        unsigned peer = local * (24 / fragment::owners);
        for (unsigned i = 0; i < 24; ++i) {
            const auto xy = group.coord(peer);
            noc_async_write_one_packet_set_state(get_noc_addr(xy & 255, xy >> 8, dst), fragment::packed);
            noc_async_write_one_packet_with_state(src, dst);
            noc_async_write_one_packet_with_state(src + fragment::packed, dst + 1024);
            peer = peer == 23 ? 0 : peer + 1;
        }
    }
    // Every owner got all partials, so both halves of the normalized
    // input have completed the earlier norm exchange on semaphore 6.
#ifdef INK_STRIPE_TREE
    ready(group, local, 6, fragment::owners);
#else
    if (local < fragment::owners) {
        group.notify(24, 6);
    }
    group.await(6, fragment::owners);
#endif
    if (local < fragment::owners) {
        scratch.pop_front(1);
    }
    gather.push_back(8);
}
#endif

template <bool Separate = false, typename States, typename Params>
inline void writer(
    unsigned local,
    unsigned blocks,
    bool controlled,
    unsigned branch,
    control::Group group,
    const States& states,
    const Params& params,
    unsigned count,
    bool retain = false,
    unsigned first_row = 0) {
    const Noc noc;
    DataflowBuffer scratch(8), x(9), gather(10), norms(12);
#ifdef INK_TINY_DOWN
    DataflowBuffer down(52);
#else
    DataflowBuffer down(16);
#endif
    stamp(0);
#ifndef INK_WIDE_PIPE
    fetch<Separate>(local, blocks, controlled, branch, states, params, count, retain, first_row, group.arg);
#endif
    stamp(1);
#ifdef INK_STRIPE_VECTOR
#ifdef INK_STRIPE_REUSE
    if (blocks == 1 && !controlled) {
        exchange(group, local, 5, gather, 8, 1, 2);
    } else
#endif
        if (blocks > 1 && count > 1) {
        distribute(group, local, count, gather);
        exchange(group, local, 6, norms, 6, controlled ? 2 : 1, 4);
    } else
#endif
    {
        exchange(group, local, 5, gather, 8, count, 2);
        if (blocks > 1) {
            exchange(group, local, 6, norms, 6, count, 4);
        }
    }
    if (!controlled) {
        return;
    }
    if (local < control::down_workers) {
        x.reserve_back(36);
    }
#ifdef INK_CORRECT_CTRL
    DataflowBuffer pair(13);
    pair.wait_front(6);
#else
    scratch.wait_front(1);
#endif
    stamp(6);
    for (unsigned i = 0; i < control::down_workers / 2; ++i) {
        const auto k = i % 4;
        auto peer = (i / 2) * 4 + (local / 12) * 2 + i % 2;
#ifdef INK_TINY_DOWN
        // Aligned contiguous tiles include the two terms and any padding.
        group.send(pair, (k / 2) * 1536, peer, x.get_write_ptr() + (local % 12) * 1536, 1536);
#elif defined(INK_CTRL_PACKET) && defined(INK_CORRECT_CTRL)
        // A peer always receives three adjacent tiles. Keep the destination
        // coordinate and the live fragment length in the packet registers.
        auto xy = group.coord(peer);
        auto src = pair.get_read_ptr() + (k / 2 * 3) * 2048;
        auto dst = x.get_write_ptr() + (local % 12 * 3) * 2048;
        noc_async_write_one_packet_set_state(get_noc_addr(xy & 255, xy >> 8, dst), count == 16 ? 2048 : count * 32);
        if (count == 16) {
#pragma GCC unroll 3
            for (unsigned j = 0; j < 3; ++j) {
                noc_async_write_one_packet_with_state(src + j * 2048, dst + j * 2048);
            }
        } else {
#pragma GCC unroll 12
            for (unsigned j = 0; j < 12; ++j) {
                noc_async_write_one_packet_with_state(src + j * 512, dst + j * 512);
            }
        }
#elif defined(INK_CORRECT_CTRL)
        for (unsigned j = 0; j < 3; ++j) {
            auto from = (k / 2 * 3 + j) * 2048;
            auto to = x.get_write_ptr() + (local % 12 * 3 + j) * 2048;
            if (count == 16) {
                group.send(pair, from, peer, to, 2048);
            } else {
                for (unsigned off = 0; off < 2048; off += 512) {
                    group.send(pair, from + off, peer, to + off, count * 32);
                }
            }
        }
#elif defined(INK_TILED_PAIR)
        // The two normalized rows occupy disjoint 16-row halves.
        // Each output worker receives one input from twelve stripes.
        for (unsigned j = 0; j < 3; ++j) {
            auto from = j * 2048 + (k / 2) * 1024;
            auto to = x.get_write_ptr() + (local % 12 * 3 + j) * 2048;
            if (count == 16) {
                group.send(scratch, from, peer, to, 1024);
            } else {
                group.send(scratch, from, peer, to, count * 32);
                group.send(scratch, from + 512, peer, to + 512, count * 32);
            }
        }
#else
        for (unsigned r = 0; r < count; ++r) {
            group.send(scratch, r * 384 + (k / 2) * 192, peer, x.get_write_ptr() + r * 2304 + local % 12 * 192, 192);
        }
#endif
    }
    noc.async_write_barrier();
    for (unsigned k = 0; k < control::down_workers / 2; ++k) {
        auto xy = group.coord((k / 2) * 4 + (local / 12) * 2 + k % 2);
        Semaphore<>(5).up(noc, xy & 255, xy >> 8, 1);
    }
    noc.async_atomic_barrier();
#ifdef INK_CORRECT_CTRL
    pair.pop_front(6);
#else
    scratch.pop_front(1);
#endif
    gather.reserve_back(8);
    if (local < control::down_workers) {
        group.await(5, 12);
        x.push_back(36);
        stamp(7);
        down.wait_front(1);
        stamp(8);
    }
#if defined(INK_CTRL_FACES) && defined(INK_CORRECT_CTRL) && !defined(INK_TINY_DOWN)
    if (count == 16) {
        share_fragments(group, local, gather, down, scratch);
        stamp(9);
#ifdef INK_STRIPE_VECTOR
        exchange(group, local, 5, norms, 6, 1, 10);
#else
        exchange(group, local, 5, norms, 6, count, 10);
#endif
        return;
    }
#endif
#ifdef INK_CTRL_PULL
    // The eight producers publish readiness. The 24 consumers pull
    // in staggered order, before the next norm exchange retires the tile.
#ifdef INK_STRIPE_TREE
    ready(group, local, 7, 8);
#else
    if (local < 8) {
        group.notify(24, 7);
    }
    group.await(7, 8);
#endif
    for (unsigned p = 0; p < 8; ++p) {
        unsigned peer = (local + p) % 8;
        auto xy = group.coord(peer);
        auto src = down.get_read_ptr();
#ifdef INK_TINY_DOWN
        noc_async_read<1024>(get_noc_addr(xy & 255, xy >> 8, src), gather.get_write_ptr() + peer * 1024, 1024);
#else
        auto dst = gather.get_write_ptr() + peer * 4096;
#ifdef INK_CORRECT_CTRL
        constexpr unsigned faces = 4;
#else
        constexpr unsigned faces = 2;
#endif
        if (count == 16) {
            noc_async_read<4096>(get_noc_addr(xy & 255, xy >> 8, src), dst, faces * 1024);
        } else {
            noc_async_read_one_packet_set_state(get_noc_addr(xy & 255, xy >> 8, src), count * 64);
#pragma GCC unroll 4
            for (unsigned j = 0; j < faces; ++j) {
                noc_async_read_one_packet_with_state(src + j * 1024, dst + j * 1024);
            }
        }
#endif
    }
    noc_async_read_barrier();
#else
    if (local < 8) {
        for (unsigned p = 0; p < 24; ++p) {
#ifdef INK_TINY_DOWN
            group.send(down, 0, p, gather.get_write_ptr() + local * 1024, 1024);
#else
#ifdef INK_CORRECT_CTRL
            if (count == 16) {
                group.send(down, 0, p, gather.get_write_ptr() + local * 4096, 4096);
                continue;
            }
            for (unsigned off : {0u, 1024u, 2048u, 3072u}) {
#else
            for (unsigned off : {0u, 1024u}) {
#endif
                group.send(down, off, p, gather.get_write_ptr() + local * 4096 + off, count * 64);
            }
#endif
        }
        group.notify(24, 7);
        down.pop_front(1);
    }
    group.await(7, 8);
#endif
    gather.push_back(8);
    stamp(9);
#ifdef INK_STRIPE_VECTOR
    exchange(group, local, 5, norms, 6, 1, 10);
#else
    exchange(group, local, 5, norms, 6, count, 10);
#endif
#ifdef INK_CTRL_PULL
    if (local < 8) {
        down.pop_front(1);
    }
#endif
}
}  // namespace ink::stripe
