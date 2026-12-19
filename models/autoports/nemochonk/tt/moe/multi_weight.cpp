// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "multi.hpp"
#if NEMO_REUSE
#include "reuse.hpp"
#endif

#include "multi_pull.hpp"

#ifdef NEMO_BISECT
#include "topk.hpp"

// While awaiting the first credit, rank the upper 256 IDs from the
// same scratch as the traffic mover. CB46 remains allocated throughout.
void upper_scores([[maybe_unused]] uint32_t u) {
    static_assert(role == expert && batch == 16 && routers == 1 && NEMO_PARALLEL_SHORTCUT);
    cb_wait_front(15, 1);
    const auto buf = get_read_ptr(46);
#ifdef NEMO_PADDED_ROUTE
    invalidate_l1_cache();
    if (reinterpret_cast<const volatile tt_l1_ptr int32_t*>(buf + 4224)[u] < 0) {
        cb_pop_front(15, 1);
        return;
    }
#endif
    cb_reserve_back(16, 1);
    BestTen list;
    scan_half<0, 256>(buf, list);
    auto keys = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_write_ptr(16));
    auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(16) + 64);
    for (uint32_t i = 0; i < 10; ++i) {
        keys[i] = list.best[i];
        ids[i] = list.top[i];
    }
    asm volatile("fence" ::: "memory");
    cb_push_back(16, 1);
    cb_pop_front(15, 1);
}
#endif

void kernel_main() {
    Timeline<28, role> tape;
    tape.mark(0);
    uint32_t bank = get_arg_val<uint32_t>(0);
    uint32_t r = get_arg_val<uint32_t>(1);
    if constexpr (role != expert) {
        uint32_t offset = get_arg_val<uint32_t>(2);
        uint32_t base = get_arg_val<uint32_t>(3);
        auto addr = get_noc_addr_from_bank_id<true>(bank, base) + offset * 2048;
#ifdef NEMO_BATCH_AHEAD
        static_assert(role == gate || role == latent);
        constexpr uint32_t prefix = NEMO_BATCH_AHEAD;
        cb_reserve_back(31, prefix);
        cb_push_back(31, prefix);
        pull<1, 96 - prefix, 2048>(addr + prefix * 2048);
#elif defined(NEMO_SHARED_W1_BFP)
        static_assert(role == shared);
        const auto w1 = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + batch));
        pull<1, 96, 1088>(w1 + r * 96 * 1088);
#else
        pull<1, 96, 2048>(addr);
#endif
        tape.mark(1);
        if constexpr (role == shared) {
#if !(NEMO_SHARED_BUS & 1)
            for (uint32_t c = 0; c < 3; ++c) {
                pull<3, 32, 2048>(addr + (96 + 32 * c) * 2048);
                tape.mark(2 + c);
            }
#endif
#if !(NEMO_SHARED_BUS & 2)
            for (uint32_t c = 0; c < 3; ++c) {
                pull<5, 24, 2048>(addr + (192 + 24 * c) * 2048);
                tape.mark(5 + c);
            }
#endif
        }
    }
    if constexpr (role != shared) {
        constexpr uint32_t kt = routed ? 24 : 32;
        constexpr uint32_t n = routed ? 4 : 3;
#ifdef NEMO_PRIME_CACHE
        // CB9 is private scratch. No credit can be published until
        // the full selector and projection join on semaphore 3.
        clear_directory();
#endif
#ifdef NEMO_BISECT
        upper_scores(2 * bank + r - 2);
        tape.mark(1);
#endif
#ifdef NEMO_BATCH_LEAD
        // Gate inputs have retired. The latent projection may still be
        // live, so its top three cache slots must not intersect either
        // the 96-tile weight or 16-row uncorrected input allocation.
        static_assert(NEMO_PRIME_CACHE && batch == 16 && NEMO_CREDITS == 3 && routers == 1);
        constexpr uint32_t offset = (NEMO_CACHE_DEPTH - 3) * kt;
        static_assert(role != latent || (offset * 576 >= 96 * 2048 && offset * 320 >= 16 * 96 * 64));
        auto early = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
        noc_semaphore_wait_min(early, 1u << 27);
        tape.mark(13);
        const uint32_t bits = *early;
        auto get_id = [bits](uint32_t j) { return (bits >> (9 * j)) & 511; };
#if NEMO_BATCH_LEAD == 2
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
        noc_async_read_set_trid(1);
#endif
        prime_columns<kt>(bank, r, get_id(0) == get_id(1) ? 1 : 3, get_id);
        tape.mark(14);
#endif
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), routers);
        tape.mark(2);
        cb_reserve_back(6, 1);
        auto buf = get_write_ptr(6);
#if NEMO_BATCH_LEAD == 2
        noc_async_read_set_trid(2);
#endif
        for (uint32_t u = 0; u < batch; ++u) {
            auto xy = get_arg_val<uint32_t>(5 + u);
            noc_async_read(get_noc_addr(xy >> 16, xy & 65535, get_arg_val<uint32_t>(4)), buf + 128 * u, 128);
        }
#if NEMO_BATCH_LEAD == 2
        // The existing full barrier after the next-use scan still
        // covers tag 1 before the first primed credit can be consumed.
        noc_async_read_barrier_with_trid(2);
        noc_async_read_set_trid(0);
#else
        noc_async_read_barrier();
#endif
        invalidate_l1_cache();
        auto ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
#ifdef NEMO_SKIP_INACTIVE
        // Non-destructive BRISC view of the immutable 128 B records.
        // The route observer uses only the first two score words for its header.
        cb_push_back(6, 1);
#endif
#if NEMO_REUSE
        cache_columns<kt, n>(bank, r, ids, tape);
#else
        for (uint32_t u = 0; u < batch; ++u) {
            for (uint32_t e = 0; e < 10; ++e) {
                uint32_t id = ids[u * 32 + e];
                auto addr = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(5 + batch + id / 64));
                pull<3, kt, 1088>(addr + (n * (id % 64) + r) * kt * 1088);
            }
            tape.mark(3 + u / 2);
        }
#endif
#ifdef NEMO_ROUTE_AUDIT
        // One W1 worker already has all the IDs in its private CB6.
        // Reuse the unneeded score half of the first row as a header.
        if (bank == 0 && r == 2) {
            static_assert(role == expert && batch <= 16);
            const auto history = get_arg_val<uint32_t>(5 + batch + 8);
            const auto layer = get_arg_val<uint32_t>(5 + batch + 9);
            auto page = [&](uint32_t step) {
                const uint32_t index = 28 * step + layer;
                return get_noc_addr_from_bank_id<true>(index % 8, history) + (index / 8) * 2048;
            };
            noc_async_read_one_packet(page(0), buf + 64, 64);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t seq = ids[16] + 1;
            ids[16] = seq;
            ids[17] = batch;
            asm volatile("fence" ::: "memory");
            if (seq < NEMO_ROUTE_AUDIT) {
                noc_async_write_one_packet(buf, page(seq), batch * 128);
            }
            noc_async_write_one_packet(buf + 64, page(0), 64);
            noc_async_write_barrier();
        }
#endif
    }
#ifdef NEMO_BATCH_NEXT_W1
    // Counter 7 on these shared, gate and expert workers is independent
    // of the router and wide counters. The down workers need no response.
    constexpr uint32_t arg = NEMO_NEXT_W1_AT, sem = 7;
    static_assert(batch == 16 && (NEMO_BATCH_NEXT_W1 == 4 || NEMO_BATCH_NEXT_W1 == 6));
    tape.mark(13);
    if constexpr (role == latent) {
        for (uint32_t i = 0; i < 8; ++i) {
            const auto xy = get_arg_val<uint32_t>(arg + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(sem)), 1);
        }
        noc_async_atomic_barrier();
    } else {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)), 3);
        tape.mark(14);
        const auto dst = get_arg_val<uint32_t>(arg);
        const auto stripe = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(arg + 1));
        auto j = get_arg_val<uint32_t>(arg + 2);
        const bool high = get_arg_val<uint32_t>(arg + 3);
        const uint32_t bytes = 12 * (high ? 2048 : 1088);
        const uint32_t packet = high ? bytes / 2 : bytes;
        const uint32_t packets = high ? 2 * NEMO_BATCH_NEXT_W1 : 3 * NEMO_BATCH_NEXT_W1 / 2;
        for (uint32_t k = 0; k < packets; ++k) {
            const uint32_t p = high ? k % 2 : 0;
            noc_async_read_one_packet(stripe + j * bytes + p * packet, dst + k * packet, packet);
            if (!high || p) {
                j = j == 39 ? 0 : j + 1;
            }
        }
        noc_async_read_barrier();
    }
#endif
    tape.mark(15);
    auto target_xy = get_arg_val<uint32_t>(5);
    tape.finish(target_xy >> 16, target_xy & 65535, bank * (role == latent ? 3 : 4) + (role == expert ? r - 2 : r));
}
