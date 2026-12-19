// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace ink::moe::prefill::resident {
#if defined(INK_MOE_QUADS) || defined(INK_MOE_FOLD_SPARSE) || !defined(INK_MOE_FOLD)
#error "Worker-expanded inputs require folded triples"
#endif

// Keep the unused lanes zero across trips through the ring. At each
// valid token only the diagonal K-lane coefficients are nonzero.
// Each low face contains the same 16 consecutive values as before.
template <bool Tile, unsigned Cells = Tile ? 9 : 8>
__attribute__((noinline)) void expand_rows(uint32_t source, uint32_t target, uint32_t first, uint32_t n) {
    auto* high = reinterpret_cast<const volatile tt_l1_ptr uint16_t*>(source);
    auto* dest = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(target);
    constexpr uint32_t length = Cells;
    for (uint32_t t = 0; t < 3 && first + t < n; ++t) {
        const uint32_t slot = t / 2 * 512 + t % 2 * 128;
        const unsigned row = first + t;
        for (unsigned k = 0; k < length; ++k) {
            for (unsigned f = 0; f < 2; ++f) {
                const unsigned origin = Tile ? k * 1024 + 256 * f + 16 * row : row * 256 + k * 32 + 16 * f;
                auto* p = high + origin;
                auto* q = dest + k * 1024 + 256 * f;
#ifdef INK_MOE_FOLD_ISSUE
                // Issue unrelated loads before the first dependent
                // store. Each half-word is still copied bit for bit.
                uint16_t v[8];
#pragma GCC unroll 2
                for (unsigned i = 0; i < 16; i += 8) {
#pragma GCC unroll 8
                    for (unsigned j = 0; j < 8; ++j) {
                        v[j] = p[i + j];
                    }
#pragma GCC unroll 8
                    for (unsigned j = 0; j < 8; ++j) {
                        q[slot + i + j * 17] = v[j];
                    }
                }
#else
#pragma GCC unroll 16
                for (unsigned j = 0; j < 16; ++j) {
                    q[slot + (j % 8) * 16 + j] = p[j];
                }
#endif
                auto* lo = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(p + (Tile ? 512 : 4096));
                auto* bottom = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(q + 640 + t * 16);
#ifdef INK_MOE_FOLD_ISSUE
                uint32_t u[8];
#pragma GCC unroll 8
                for (unsigned j = 0; j < 8; ++j) {
                    u[j] = lo[j];
                }
#pragma GCC unroll 8
                for (unsigned j = 0; j < 8; ++j) {
                    bottom[j] = u[j];
                }
#else
#pragma GCC unroll 8
                for (unsigned j = 0; j < 8; ++j) {
                    bottom[j] = lo[j];
                }
#endif
            }
        }
    }
}

#ifdef INK_MOE_FOLD_GRID
#if defined(INK_MOE_ROTATE) || defined(INK_MOE_ROUTER_PAIR)
#error "The nine-column exchange needs synchronized team stripes"
#endif
#ifdef INK_MOE_FOLD_PUBLISH
// Convert only consecutive peers of this 9-worker team into contiguous
// rectangles. Every coordinate of every expanded row must occur in
// the validated route list at exactly its expected position.
struct StripeDelivery {
    struct Region {
        uint32_t corners;
        uint16_t count;
        bool inside;
    };
    uint32_t count = 0;
    Region spans[9];
    void init(uint32_t worker) {
        const unsigned begin = worker / 9 * 9;
        const auto partner = [&](unsigned member) { return xy(begin + member); };
        for (unsigned i = 0; i < 9;) {
            const unsigned first = partner(i);
            const unsigned x = first & 255, y = first >> 8;
            unsigned w = 1, h = 1;
#ifdef INK_MOE_FOLD_CAST
            while (i + w < 9 && x + w < 256 && partner(i + w) == first + w) {
                ++w;
            }
            while (i + (h + 1) * w <= 9 && y + h < 256) {
                unsigned j = 0;
                for (; j < w; ++j) {
                    if (partner(i + h * w + j) != first + h * 256 + j) {
                        break;
                    }
                }
                if (j < w) {
                    break;
                }
                ++h;
            }
#endif
            const unsigned end = i + w * h;
            const unsigned last = partner(end - 1);
            spans[count++] = {first | (last << 16), static_cast<uint16_t>(w * h), i <= worker % 9 && worker % 9 < end};
            i = end;
        }
    }

    void send(const Noc& noc, unsigned source, unsigned target) const {
        constexpr bool reverse = noc_index != 0;
        for (unsigned i = 0; i < count; ++i) {
            const Region r = spans[i];
            const unsigned p = r.corners & 65535, q = r.corners >> 16;
            if (r.count == 1) {
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    16384,
                    {.addr = source},
                    {.noc_x = p & 255, .noc_y = p >> 8, .addr = target});
            }
#ifdef INK_MOE_FOLD_CAST
            else {
                const unsigned a = reverse ? q : p, b = reverse ? p : q;
                if (r.inside) {
                    noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                        UnicastEndpoint{},
                        MulticastEndpoint{},
                        16384,
                        r.count,
                        {.addr = source},
                        {.noc_x_start = a & 255,
                         .noc_y_start = a >> 8,
                         .noc_x_end = b & 255,
                         .noc_y_end = b >> 8,
                         .addr = target});
                } else {
                    noc.async_write_multicast(
                        UnicastEndpoint{},
                        MulticastEndpoint{},
                        16384,
                        r.count,
                        {.addr = source},
                        {.noc_x_start = a & 255,
                         .noc_y_start = a >> 8,
                         .noc_x_end = b & 255,
                         .noc_y_end = b >> 8,
                         .addr = target});
                }
            }
#else
            (void)q;
            (void)reverse;
#endif
        }
        noc.async_write_barrier();
    }
};
#endif
// Each team forms one copy of X for its nine different W13 columns.
// CB0 has completed its 72-page router rotations on every worker.
// Use its first eight pages as a raw stripe followed by two expanded
// stripes. CB7 receives nine of those expanded stripes in K order.
struct FoldGrid {
    const Noc noc;
    const uint32_t worker;
    const uint32_t chunk = worker % 9;
    const uint32_t raw = DataflowBuffer(0).get_write_ptr();
    uint32_t step = 0;
#ifdef INK_MOE_FOLD_PUBLISH
    StripeDelivery delivery{};
    void init() {
        delivery.init(worker);
#else
    void init() const {
#endif
        noc.async_write_zeros(DataflowBuffer(0), 24 * 2048);
        noc.write_zeros_l1_barrier();
    }
    void gather(
        DataflowBuffer& dst, const volatile tt_l1_ptr Compact* plan, uint32_t b, uint32_t blocks, uint32_t cache) {
        const uint32_t n = plan->length[b];
        for (unsigned j = 0; j < n; ++j) {
            const auto index = (j + worker) % n;
            const auto token = unpack_token(plan->token[b][index], blocks);
            const auto peer = xy(token % workers);
            const auto src = cache + token / workers * 9216 + chunk * 512;
            for (unsigned h = 0; h < 2; ++h) {
                noc.async_read(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    512,
                    {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = src + 4608 * h},
                    {.addr = raw + (index + h * 16) * 512});
            }
        }
        noc.async_read_barrier();
        unsigned first = 0;
        do {
            const unsigned parity = step % 2;
            const auto stripe = raw + (1 + parity) * 16384;
            expand_rows<false>(raw, stripe, first, n);
            dst.reserve_back(72);
#ifdef INK_MOE_FOLD_PUBLISH
            // All nine destinations own a fresh CB57 pointer, even
            // when a partial router row left CB7 half a ring ahead.
            auto arrive = [&](unsigned sem) {
                Semaphore<> ready(sem);
                for (unsigned j = 1; j < 9; ++j) {
                    const auto peer = xy(worker - chunk + (chunk + j) % 9);
                    ready.up(noc, peer & 255, peer >> 8, 1);
                }
                ready.wait_min(8 * (step + 1));
            };
            // The first fence reserves every destination, the second
            // retires all writes before exposing the matrix operand.
            arrive(3);
            delivery.send(noc, stripe, dst.get_write_ptr() + chunk * 16384);
            arrive(4);
#else
            // Every notification for step k+1 follows its sender's
            // completed reads for k. The two parity counters prevent
            // a faster peer's next arrival from satisfying this wait.
            Semaphore<> ready(3 + parity);
            for (unsigned j = 1; j < 9; ++j) {
                const auto peer = xy(worker - chunk + (chunk + j) % 9);
                ready.up(noc, peer & 255, peer >> 8, 1);
            }
            ready.wait_min(8 * (step / 2 + 1));
            for (unsigned j = 0; j < 9; ++j) {
                const unsigned index = (chunk + j) % 9;
                const auto peer = xy(worker - chunk + index);
                noc.async_read(
                    UnicastEndpoint{},
                    dst,
                    16384,
                    {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = stripe},
                    {.offset_bytes = index * 16384});
            }
            noc.async_read_barrier();
#endif
            dst.push_back(72);
            ++step;
            first += 3;
        } while (first < n);
    }
};
#endif

#ifdef INK_MOE_FOLD_TEAMS
// Each partition has four identical groups of nine W2 workers.
// One source tile per worker supplies all peers for up to six
// consecutive triples. Keep two full blocks alive per source.
struct DownGrid {
    const Noc noc;
    const uint32_t worker;
    const uint32_t slot = worker / 3 % 9;
    const uint32_t origin = worker - 3 * slot;
    const uint32_t raw = DataflowBuffer(60).get_write_ptr();
    const uint32_t base;
    void init() const {
        noc.async_write_zeros(DataflowBuffer(60), 13 * 2048);
        noc.write_zeros_l1_barrier();
    }
    unsigned gather(DataflowBuffer& dst, const volatile tt_l1_ptr Compact* plan, uint32_t i, uint32_t b) const {
#ifdef INK_MOE_TIMES
        const auto begin = get_timestamp_32b();
#endif
        const auto source = xy(b % teams * 9 + slot);
        noc.async_read(
            UnicastEndpoint{},
            UnicastEndpoint{},
            2048,
            {.noc_x = source & 255, .noc_y = source >> 8, .addr = base + b / teams * 2048},
            {.addr = raw});
        noc.async_read_barrier();
#ifdef INK_MOE_TIMES
        auto elapsed = get_timestamp_32b() - begin;
#else
        constexpr unsigned elapsed = 0;
#endif
        const unsigned n = plan->length[b];
        const unsigned block = raw + 2048 * (1 + 6 * (i % 2));
        for (unsigned first = 0; first < n; first += 3) {
            expand_rows<true, 1>(raw, block + 2048 * (first / 3), first, n);
        }
        Semaphore<> ready(3 + i % 2);
        for (unsigned j = 1; j < 9; ++j) {
            const auto peer = xy(origin + 3 * ((slot + j) % 9));
            ready.up(noc, peer & 255, peer >> 8, 1);
        }
        ready.wait_min(8 * (i / 2 + 1));
        for (unsigned first = 0; first < n; first += 3) {
            dst.reserve_back(9);
#ifdef INK_MOE_TIMES
            const auto start = get_timestamp_32b();
#endif
            for (unsigned j = 0; j < 9; ++j) {
                const unsigned index = (slot + j) % 9;
                const auto peer = xy(origin + 3 * index);
                noc.async_read(
                    UnicastEndpoint{},
                    dst,
                    2048,
                    {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = block + 2048 * (first / 3)},
                    {.offset_bytes = index * 2048});
            }
            noc.async_read_barrier();
#ifdef INK_MOE_TIMES
            elapsed += get_timestamp_32b() - start;
#endif
            dst.push_back(9);
        }
        return elapsed;
    }
};
#elif defined(INK_MOE_FOLD_LOCAL)
// W2 consumes nine tiles per triple. CB60 holds the original 16-token
// block and CB56 cycles through eight expanded groups.
inline unsigned gather_down(
    DataflowBuffer& dst, const volatile tt_l1_ptr Compact* plan, uint32_t worker, uint32_t b, uint32_t base) {
    const Noc noc;
    DataflowBuffer raw(60);
#ifdef INK_MOE_TIMES
    const auto begin = get_timestamp_32b();
#endif
    for (unsigned j = 0; j < 9; ++j) {
        const unsigned index = (j + worker / 3) % 9;
        const auto peer = xy(b % teams * 9 + index);
        noc.async_read(
            UnicastEndpoint{},
            raw,
            2048,
            {.noc_x = peer & 255, .noc_y = peer >> 8, .addr = base + b / teams * 2048},
            {.offset_bytes = index * 2048});
    }
    noc.async_read_barrier();
#ifdef INK_MOE_TIMES
    const auto elapsed = get_timestamp_32b() - begin;
#else
    constexpr unsigned elapsed = 0;
#endif
    const unsigned n = plan->length[b];
    for (unsigned first = 0; first < n; first += 3) {
        dst.reserve_back(9);
        expand_rows<true>(raw.get_write_ptr(), dst.get_write_ptr(), first, n);
        dst.push_back(9);
    }
    return elapsed;
}
#endif
}  // namespace ink::moe::prefill::resident
