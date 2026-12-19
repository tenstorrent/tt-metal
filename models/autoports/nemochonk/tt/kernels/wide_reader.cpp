// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#ifdef NEMO_B1_SCALE
#include "b1_scale.hpp"
#endif
#include "substep.hpp"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    const uint32_t gamma = get_arg_val<uint32_t>(0);
    const uint32_t sem = get_arg_val<uint32_t>(2);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto src = TensorAccessor(args, gamma, 6144);
#ifdef NEMO_SUBSTEP
    Substep clock(get_arg_val<uint32_t>(
        3 + workers
#ifdef MIXER
        + MIXER
#endif
        ));
#else
    Substep clock;
#endif
    clock.mark(0);
    cb_reserve_back(3, 9);
    cb_push_back(3, 9);
    cb_reserve_back(5, 3);
    noc_async_read(src.get_noc_addr(0), get_write_ptr(5), 6144);
    cb_reserve_back(6, 1);
    auto s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(6));
#ifdef NEMO_B1_SCALE
    fill_b1_scale(s);
#else
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
#endif
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(5, 3);
    cb_wait_front(10, 3);
    clock.mark(1);
#ifdef NEMO_PROJECTION_RELEASE
    static_assert(workers == 32);
    auto release = [&](uint32_t phase) {
        constexpr auto mode = NEMO_PROJECTION_RELEASE;
        const bool groups = mode == 2 || mode == 4 || (mode == 1 && phase == 2);
        const bool write = mode == 3 || mode == 4 || (mode == 5 && phase == 2);
        const auto address = get_semaphore(1);
        // This core owns its local copy. The source remains immutable
        // through the last nonposted phase write.
        if (write) {
            noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address), phase);
        }
        for (uint32_t i = 0; i < workers; i += groups ? 4 : 1) {
            const auto xy = get_arg_val<uint32_t>(3 + i);
            const auto dst = get_noc_addr(xy >> 16, xy & 65535, address);
            if (write) {
                noc_async_write_one_packet(address, dst, 4);
            } else {
                noc_semaphore_inc(dst, 1);
            }
        }
        if (write) {
            noc_async_write_barrier();
        } else {
            noc_async_atomic_barrier();
        }
    };
    release(1);
#else
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
#endif

#ifdef MIXER
    // All packed head projections have arrived. Release the mixer workers.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), workers);
    clock.mark(2);
#ifndef NEMO_HEAD_NOTIFY
    for (uint32_t i = 0; i < MIXER; ++i) {
        const auto xy = get_arg_val<uint32_t>(3 + workers + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(3)), 1);
    }
    noc_async_atomic_barrier();
#endif
    auto done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_wait(done, MIXER_DONE);
    clock.mark(3);
    noc_semaphore_set(done, 0);
#ifdef NEMO_PROJECTION_RELEASE
    release(2);
#else
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
#endif
#endif
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    noc_semaphore_wait_min(ready, 4);
    clock.mark(4);
    noc_semaphore_set(ready, 0);
#ifdef NEMO_PARALLEL_GAINS
    // The same TP completion that releases CB4 locally permits the two
    // helpers to read their four pages from this site's receive slots.
    static_assert(workers == 32 && MIXER == 6);
#ifdef NEMO_SUBSTEP
    constexpr uint32_t first = 4 + workers + MIXER;
#else
    constexpr uint32_t first = 3 + workers + MIXER;
#endif
    for (uint32_t i = 0; i < 2; ++i) {
        const auto xy = get_arg_val<uint32_t>(first + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
    }
#endif
#ifdef MOE
    cb_reserve_back(4, 16);
    cb_push_back(4, 16);
    cb_reserve_back(16, 1);
    cb_push_back(16, 1);
#ifdef NEMO_EXPERT_GAINS
    static_assert(workers == 32);
    // Each helper owns an independent copy of semaphores 2 and 7.
    // Notify on TP completion, then on the existing 32-writer join.
    auto publish = [](uint32_t id) {
#ifdef NEMO_SUBSTEP
        constexpr uint32_t first = 4 + workers;
#else
        constexpr uint32_t first = 3 + workers;
#endif
        for (uint32_t i = 0; i < 3; ++i) {
            const auto xy = get_arg_val<uint32_t>(first + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(id)), 1);
        }
    };
    publish(2);
#endif
    cb_wait_front(15, 1);
    clock.mark(5);
    for (uint32_t i = 0; i < workers; ++i) {
        auto xy = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(6)), 1);
    }
    noc_async_atomic_barrier();
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7)), workers);
    clock.mark(6);
    cb_pop_front(15, 1);
#ifdef NEMO_EXPERT_GAINS
    publish(7);
    noc_async_atomic_barrier();
#ifdef NEMO_SUBSTEP
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 3);
#endif
#else
    cb_reserve_back(14, 3);
    cb_push_back(14, 3);
#endif
#else
    cb_reserve_back(4, 12);
    cb_push_back(4, 12);
#endif
    cb_pop_front(10, 3);
    clock.mark(7);
#ifdef NEMO_PARALLEL_GAINS
    noc_async_atomic_barrier();
#endif
#if defined(NEMO_SUBSTEP) && !defined(MOE)
#ifdef NEMO_PARALLEL_GAINS
    // W1 already counted all 32 arrivals on this core's semaphore 2.
    // Marker 6 records local completion. Marker 5 includes both helpers.
    cb_wait_front(15, 1);
    clock.mark(6);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), workers + 2);
#else
    // Marker 7 precedes the compute tail. CB12 is the final packed output.
    cb_wait_front(12, 9);
#endif
    clock.mark(5);
#endif
}
