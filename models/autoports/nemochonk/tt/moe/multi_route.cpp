// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "timeline.hpp"
#include "topk.hpp"
constexpr uint32_t batch = get_compile_time_arg_val(0);
constexpr uint32_t routers = get_compile_time_arg_val(1);
constexpr uint32_t rows = batch / routers;
constexpr uint32_t worker_arg = 7 + batch;
uint64_t remote(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }
void notify(uint32_t worker, uint32_t id) {
    noc_semaphore_inc(remote(get_arg_val<uint32_t>(worker_arg + worker), get_semaphore(id)), 1);
}
void kernel_main() {
    Timeline<28, 8> tape;
    tape.mark(0);
    const uint32_t first = get_arg_val<uint32_t>(0);
#ifdef NEMO_PARALLEL_SHORTCUT
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), batch);
    tape.mark(1);
#else
    auto addr = [&](uint32_t i, uint32_t arg) {
        return remote(get_arg_val<uint32_t>(7 + first + i * routers), get_arg_val<uint32_t>(arg));
    };
    constexpr auto gargs = TensorAccessorArgs<2>();
    constexpr auto bargs = TensorAccessorArgs<gargs.next_compile_time_args_offset()>();
    const auto gamma = TensorAccessor(gargs, get_arg_val<uint32_t>(5), 6144);
    const auto bias = TensorAccessor(bargs, get_arg_val<uint32_t>(6), 2048);
    cb_reserve_back(3, 9 * rows);
    cb_reserve_back(5, 3);
    cb_reserve_back(6, 1);
    cb_reserve_back(14, 3);
    for (uint32_t u = 0; u < rows; ++u) {
#ifdef NEMO_FP32_IN
        constexpr uint32_t size = 36864;
#else
        constexpr uint32_t size = 18432;
#endif
        noc_async_read(addr(u, 1), get_write_ptr(3) + u * size, size);
    }
    noc_async_read(gamma.get_noc_addr(0), get_write_ptr(5), 6144);
    auto buffer = get_write_ptr(14);
    noc_async_read(bias.get_noc_addr(0), buffer, 2048);
    auto scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(3, 9 * rows);
    cb_push_back(5, 3);
    tape.mark(1);
#ifdef NEMO_GATE_FRACTION
    constexpr uint32_t columns = 9;
#elif defined(NEMO_GATE_CORRECTION)
    constexpr uint32_t columns = 6;
#else
    constexpr uint32_t columns = 3;
#endif
    for (uint32_t u = 0; u < rows; ++u) {
        cb_wait_front(10, columns);
        noc_async_write(get_read_ptr(10), addr(u, 2), columns * 2048);
        noc_async_write_barrier();
        cb_pop_front(10, columns);
    }
#endif
    // First 24 are latent workers, followed by 32 expert-up workers.
    // The first 16 expert-up workers also own the router columns.
    for (uint32_t i = 0; i < 40; ++i) {
        notify(i, 1);
    }
    noc_async_atomic_barrier();
#ifdef NEMO_SELECT_EARLY
    // Top-k reads only the 16 gate results. The 24 latent workers
    // instead join the selectors on semaphore 7, before cache reuse.
    static_assert(batch == 16 && routers == 1 && NEMO_PARALLEL_SHORTCUT);
    constexpr uint32_t projections = 16, deferred = 24;
#else
    constexpr uint32_t projections = 40;
#ifdef NEMO_PARALLEL_SHORTCUT
    constexpr uint32_t deferred = 0;
#endif
#endif
#ifdef NEMO_BATCH_LEAD
    static_assert(NEMO_SELECT_EARLY && batch == 16 && projections == 16);
    auto early = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
    noc_semaphore_wait(early, projections);
    tape.mark(4);
    constexpr uint32_t started = 8;
    for (uint32_t i = 0; i < started; ++i) {
        notify(40 + i, 2);
    }
    noc_async_atomic_barrier();
#elif defined(NEMO_PARALLEL_SHORTCUT)
    constexpr uint32_t started = 0;
#endif
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), projections);
    tape.mark(2);
#ifdef NEMO_PARALLEL_SHORTCUT
    for (uint32_t i = started; i < batch; ++i) {
        notify(40 + i, 2);
    }
    noc_async_atomic_barrier();
#ifdef NEMO_BATCH_LEAD
    // All gate workers have drained both tiles, including the last
    // references to the alias with the low weight cache. The first
    // selector alone adds its packed IDs to the sixteen notifications.
    noc_semaphore_wait_min(early, projections + (1u << 27));
    const uint32_t first_ids = *early - projections;
    noc_semaphore_set(early, 0);
    asm volatile("fence" ::: "memory");
    tape.mark(5);
    for (uint32_t i = 0; i < 56; ++i) {
        const auto peer = get_arg_val<uint32_t>(worker_arg + i);
        noc_semaphore_inc(remote(peer, get_semaphore(7)), first_ids);
    }
    noc_async_atomic_barrier();
    tape.mark(6);
#endif
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)), batch + deferred);
    tape.mark(3);
#else
    for (uint32_t u = 0; u < rows; ++u) {
        noc_async_read(addr(u, 3), buffer + 2048, 2048);
        noc_async_read_barrier();
        select_experts(buffer);
        tape.mark(3 + u);
        noc_async_write(buffer + 4096, addr(u, 4), 128);
        noc_async_write_barrier();
    }
#endif
#if NEMO_HALF_ROW
    // Shortcut, projection and top-k counters have reached their final
    // values on this coordinator. Clear before waking any W1 sender.
    static_assert(routers == 1 && batch <= 16);
    for (uint32_t i = 1; i <= 7; ++i) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), 0);
    }
    asm volatile("fence" ::: "memory");
#endif
    for (uint32_t i = 0; i < 56; ++i) {
        notify(i, 3);
        if (i >= 24) {
            notify(i, 4);
        }
    }
    noc_async_atomic_barrier();
    if (first == 0) {
        // Each row has its own activation buffer. Release its down projection
        // while the producers immediately start the following row.
#if !NEMO_MOE_PIPELINE
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
#endif
        constexpr uint32_t parts =
#if NEMO_HALF_ROW
            2;
#else
            1;
#endif
#ifdef NEMO_FIRST_STRIPE
        // Counter 1 already contains one shortcut contribution per user.
        // No expert worker can run before the shortcut barrier above.
        static_assert(routers == 1 && NEMO_MOE_PIPELINE);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), batch + 32);
        for (uint32_t i = 0; i < 24; ++i) {
            notify(i, 5);
        }
        noc_async_atomic_barrier();
#endif
        for (uint32_t u = 0; u < batch * parts; ++u) {
#if NEMO_MOE_PIPELINE
#if NEMO_HALF_ROW
            // Each group receives exactly 32 increments in its six bits.
            // Five groups fit per word, with seven words for up to 32.
            auto* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1 + u / 5));
            const uint32_t shift = 6 * (u % 5);
            while (((*counter >> shift) & 0x3f) != 32) {
                invalidate_l1_cache();
            }
#else
            // A producer may finish the high half first with respect to
            // another producer. Each 8-bit field has exactly 32 arrivals.
            auto* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3 + u / 4));
            const uint32_t shift = 8 * (u % 4);
            while (((*counter >> shift) & 0xff) != 32) {
                invalidate_l1_cache();
            }
#endif
            for (uint32_t i = 0; i < 24; ++i) {
                notify(i, 5);
            }
#else
            noc_semaphore_wait(ready, 32);
            noc_semaphore_set(ready, 0);
            for (uint32_t i = 0; i < 56; ++i) {
                notify(i, 5);
            }
#endif
            noc_async_atomic_barrier();
            tape.mark(7 + u / (2 * parts));
        }
    }
    tape.mark(15);
    auto target_xy = get_arg_val<uint32_t>(7);
    tape.finish(target_xy >> 16, target_xy & 65535, first);
}
