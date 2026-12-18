// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/dm.hpp"
#include "shape.hpp"

namespace ink::distributed {
inline void barrier(control::Group group, unsigned local) {
    const auto xy = group.coord(0);
    Semaphore<>(3).up(Noc(), xy & 255, xy >> 8, 1);
    if (!local) {
        group.await(3, 24);
        group.notify(24, 4);
    }
    group.await(4, 1);
}
#ifdef INK_ROW_STREAM
inline void publish(unsigned n) {
    // Signal n says local slot n is complete (unless n == slots)
    // and all packets for the peer's slot n-1 have been received.
    // Both transport RISCs consume this event without resetting it.
    if (n) {
        // The first 24 columns forward direction 1 over direction 0.
        // Their counter for direction 1 sees direct packets only. The
        // second half has the opposite assignment.
#ifdef INK_ROW_SQUARE
        const unsigned direct = 1 - (get_arg_val<uint32_t>(1) & 1);
#else
        constexpr unsigned direct = 0;
#endif
        auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(45 + direct));
        noc_semaphore_wait_min(count, n * 3);
    }
    // At most eight local slots. The final arrival can advance
    // slot zero's cumulative port counter by another full group.
    Semaphore<>(n % 8).up(Noc(), get_arg_val<uint32_t>(43), get_arg_val<uint32_t>(44), 1);
}
#ifdef INK_ROW_PRODUCER
inline void release(unsigned n) {
    const auto leader = get_arg_val<uint32_t>(47 + n / 4);
    Semaphore<>(n % 4).up(Noc(), leader & 255, leader >> 8, 1);
}
#endif
inline void exchange(const Job& p) {
    publish(p.slots());
    auto* first = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(45));
    auto* second = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(46));
#ifdef INK_ROW_SQUARE
    // publish(slots) accounted for every packet on the direct-only
    // edge. The other edge delivers one direct and one forwarded copy.
    noc_semaphore_wait_min((p.group & 1) ? second : first, 6 * p.slots());
#else
    noc_semaphore_wait_min(second, 6 * p.slots());
#endif
    noc_semaphore_set(first, 0);
    noc_semaphore_set(second, 0);
    Noc().async_atomic_barrier();
}
#else
inline void exchange(const Job& p) {
    const auto px = get_arg_val<uint32_t>(43), py = get_arg_val<uint32_t>(44);
    const Noc noc;
    // The first peer fills its own quarter at the same offsets. Only
    // after every packet is visible may that quarter be forwarded.
    auto step = [&](unsigned sem, unsigned packets) {
        Semaphore<>(sem).up(noc, px, py, 1);
        auto count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(45 + sem));
        noc_semaphore_wait_min(count, packets);
        noc_semaphore_set(count, 0);
    };
    step(0, 3 * p.slots());
    step(1, 6 * p.slots());
}
#endif
#ifdef INK_ROW_OWNER
template <typename Tensor>
inline void project(const Job& p, const Tensor& dst, unsigned base) {
    auto coord = [](unsigned i) { return get_arg_val<uint32_t>(48 + i); };
    // During control, semaphore 3 is only targeted at group leaders.
    // Worker 23 is never a leader. It can collect arrivals from groups
    // whose final half completed before other groups reached exchange.
    const Noc noc;
    auto root = coord(23);
    Semaphore<>(3).up(noc, root & 255, root >> 8, 1);
    if (p.worker() == 23) {
        Semaphore<>(3).wait(96);
        Semaphore<>(3).set(0);
        for (unsigned j = 0; j < 96; ++j) {
            unsigned xy = coord(j);
            Semaphore<>(4).up(noc, xy & 255, xy >> 8, 1);
        }
        noc.async_atomic_barrier();
    }
    Semaphore<>(4).wait(1);
    Semaphore<>(4).set(0);
    DataflowBuffer raw(0), out(17);
    auto write = [&](unsigned i) {
        out.wait_front(1);
        noc_async_write(out.get_read_ptr(), dst.get_noc_addr((p.start / 32 + p.tile(i)) * 70 + p.column(i)), 4096);
        noc_async_write_barrier();
        out.pop_front(1);
    };
    for (unsigned i = p.begin(); i < p.end(); ++i) {
        const unsigned task = p.source(i);
        raw.reserve_back(144);
        for (unsigned j = 0; j < 24; ++j) {
            unsigned peer = (p.local + j) % 24;
            const unsigned xy = coord(task % 4 * 24 + peer);
            noc.async_read(
                UnicastEndpoint{},
                raw,
                12288,
                {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = base + task / 4 * 12288},
                {.offset_bytes = peer * 12288});
        }
        noc.async_read_barrier();
        raw.push_back(144);
#ifdef INK_ROW_PREFETCH
        if (i > p.begin()) {
            write(i - 1);
        }
#else
        write(i);
#endif
    }
#ifdef INK_ROW_PREFETCH
    if (p.begin() < p.end()) {
        write(p.end() - 1);
    }
#endif
}
#endif
}  // namespace ink::distributed
void kernel_main() {
    using namespace ink;
    const distributed::Job p;
    constexpr auto a = TensorAccessorArgs<0>();
    auto params = TensorAccessor(a, get_arg_val<uint32_t>(16));
    auto dst = TensorAccessor(TensorAccessorArgs<a.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(17));
    const control::Group group{19};
    DataflowBuffer raw(0), result(7), out(17), done(19), rows(20);
    const unsigned base = rows.get_write_ptr();
    stripe::stamp(16);
    for (unsigned slot = p.first(); slot < p.first() + p.slots(); ++slot) {
        if (!p.own(slot)) {
            Noc().async_write_zeros(rows, 12288, {.offset_bytes = slot * 12288});
            Noc().write_zeros_l1_barrier();
#ifdef INK_ROW_STREAM
            distributed::publish(slot - p.first());
#endif
            stripe::stamp(17 + slot - p.first());
            continue;
        }
        for (unsigned half = 0; half < 2; ++half) {
            distributed::barrier(group, p.local);
            // The pipelined reader supplies both states and parameters.
            stripe::writer(p.local, p.blocks, p.controlled, p.branch(slot), group, params, params, 16);
            result.wait_front(3);
            done.reserve_back(1);
            done.push_back(1);
#if defined(INK_ROW_PULL)
            if (!p.mlp) {
                // Form the two contiguous, 32-row BF16 tiles for each K
                // position. The receiver needs one read of this entire
                // 12 KiB span and no interleaving pass.
                for (unsigned j = 0; j < 3; ++j) {
                    const auto dest = base + slot * 12288 + j * 4096 + half * 1024;
                    group.send(result, j * 2048, p.local, dest, 1024);
                    group.send(result, j * 2048 + 1024, p.local, dest + 2048, 1024);
                }
            } else
#endif
            {
                group.send(result, 0, p.local, base + slot * 12288 + half * 6144, 6144);
            }
            noc_async_write_barrier();
            result.pop_front(3);
        }
#ifdef INK_ROW_STREAM
        distributed::publish(slot - p.first());
#ifdef INK_ROW_PRODUCER
        const auto n = slot - p.first();
        // Each ordered stage-one stream sends slot k then forwards
        // k-1. After six packets per slot plus direct k+1 the two copies of k have
        // arrived. Stage zero is already fenced by publish(n).
        if (n >= 2) {
            const auto counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(46));
            noc_semaphore_wait_min(counter, 6 * (n - 1) + 3);
        }
        distributed::release(n);
#endif
#endif
        stripe::stamp(17 + slot - p.first());
    }
    distributed::exchange(p);
#ifdef INK_ROW_PRODUCER
    distributed::release(p.slots());
    Noc().async_atomic_barrier();
#else
    stripe::stamp(23);
#ifdef INK_ROW_OWNER
    if (!p.mlp) {
        distributed::project(p, dst, base);
        return;
    }
#endif
#ifdef INK_ROW_PULL
    // CB20 is now read-only for the entire projection. Each requester
    // manages its own CB0 and no writer ever touches a peer's CB0.
    if (!p.mlp) {
        distributed::barrier(group, p.local);
    }
#endif
    for (unsigned slot = 0; p.task(slot) < p.tasks(); ++slot) {
        stripe::stamp(24 + 2 * slot);
        if (p.mlp) {
            auto low =
                TensorAccessor(TensorAccessorArgs<a.next_compile_time_args_offset()>(), get_arg_val<uint32_t>(18));
            for (unsigned r = 0; r < 32; ++r) {
                const auto addr = base + slot * 12288 + r * 384;
                noc_async_write(addr, dst.get_noc_addr(p.row(slot) + r, p.local * 192), 192);
                noc_async_write(addr + 192, low.get_noc_addr(p.row(slot) + r, p.local * 192), 192);
            }
            noc_async_write_barrier();
            stripe::stamp(25 + 2 * slot);
            continue;
        }
        raw.reserve_back(144);
#ifdef INK_ROW_PULL
        if (p.projects(slot, p.local) || p.projects(slot, p.local + 24) || p.projects(slot, p.local + 48)) {
            const Noc noc;
#ifdef INK_ROW_SPLIT
            DataflowBuffer free_slot(23), ready(24);
            free_slot.reserve_back(1);
            free_slot.push_back(1);
            constexpr unsigned sources = 12;
#else
            constexpr unsigned sources = 24;
#endif
            for (unsigned j = 0; j < sources; ++j) {
                unsigned peer = (p.local + j) % 24;
                const unsigned xy = group.coord(peer);
                noc.async_read(
                    UnicastEndpoint{},
                    raw,
                    12288,
                    {.noc_x = xy & 255, .noc_y = xy >> 8, .addr = base + slot * 12288},
                    {.offset_bytes = peer * 12288});
            }
            noc.async_read_barrier();
#ifdef INK_ROW_SPLIT
            ready.wait_front(1);
            ready.pop_front(1);
#endif
        }
#else
        distributed::barrier(group, p.local);
#ifdef INK_ROW_CAST
        // Send every face to the full group, including any idle columns.
        // They reserve the same scratch as the projection owners.
        const auto count = get_arg_val<uint32_t>(47);
        for (unsigned rect = 0; rect < count; ++rect) {
            auto bounds = get_arg_val<uint32_t>(48 + rect);
            unsigned l = bounds & 255, t = bounds >> 8 & 255, r = bounds >> 16 & 255, b = bounds >> 24;
            unsigned n = (r - l + 1) * (b - t + 1);
            bool self = my_x[0] >= l && my_x[0] <= r && my_y[0] >= t && my_y[0] <= b;
            constexpr bool reverse = noc_index != 0;
            auto route = get_noc_multicast_addr(reverse ? r : l, reverse ? b : t, reverse ? l : r, reverse ? t : b, 0);
            auto send = [&](unsigned src, unsigned dst) {
                if (n == 1) {
                    noc_async_write(src, get_noc_addr(l, t, dst), 1024);
                } else if (self) {
                    noc_async_write_multicast_loopback_src(src, route + dst, 1024, n);
                } else {
                    noc_async_write_multicast<1024>(src, route + dst, 1024, n);
                }
            };
            for (unsigned j = 0; j < 3; ++j) {
                unsigned target = raw.get_write_ptr() + (p.local * 3 + j) * 2048;
                for (unsigned half = 0; half < 2; ++half) {
                    auto source = base + slot * 12288 + half * 6144 + j * 2048;
                    send(source, target + half * 1024);
                    send(source + 1024, target + 72 * 2048 + half * 1024);
                }
            }
        }
#else
        for (unsigned peer = 0; peer < 24; ++peer) {
            unsigned owner = (peer + p.local) % 24;
            if (!(p.projects(slot, owner) || p.projects(slot, owner + 24) || p.projects(slot, owner + 48))) {
                continue;
            }
            for (unsigned j = 0; j < 3; ++j) {
                unsigned target = raw.get_write_ptr() + (p.local * 3 + j) * 2048;
                for (unsigned half = 0; half < 2; ++half) {
                    unsigned source = slot * 12288 + half * 6144 + j * 2048;
                    group.send(rows, source, owner, target + half * 1024, 1024);
                    group.send(rows, source + 1024, owner, target + 72 * 2048 + half * 1024, 1024);
                }
            }
        }
#endif
        noc_async_write_barrier();
        distributed::barrier(group, p.local);
#endif
        raw.push_back(144);
        stripe::stamp(25 + 2 * slot);
        for (unsigned col = p.local; col < 72; col += 24) {
            if (!p.projects(slot, col)) {
                continue;
            }
            out.wait_front(1);
            noc_async_write(out.get_read_ptr(), dst.get_noc_addr(p.row(slot) / 32 * 70 + col), 4096);
            noc_async_write_barrier();
            out.pop_front(1);
        }
    }
#ifdef INK_STRIPE_COUNTERS
    stripe::stamp(72);
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto arg = 48 + get_arg_val<uint32_t>(47);
    const auto clock = TensorAccessor(c, get_arg_val<uint32_t>(arg));
    const auto row = p.start / 1024 * 96 + p.group * 24 + p.local;
    noc_async_write(DataflowBuffer(39).get_write_ptr(), clock.get_noc_addr(row), 512);
    noc_async_write_barrier();
#endif
#endif
}
