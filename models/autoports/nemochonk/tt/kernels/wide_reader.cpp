// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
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
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = i % 128 < 8 ? 0x3f803f80 : 0;
    }
    cb_push_back(6, 1);
    noc_async_read_barrier();
    cb_push_back(5, 3);
    cb_wait_front(10, 3);
    clock.mark(1);
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();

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
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
#endif
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    noc_semaphore_wait_min(ready, 4);
    clock.mark(4);
    noc_semaphore_set(ready, 0);
#ifdef MOE
    cb_reserve_back(4, 16);
    cb_push_back(4, 16);
    cb_reserve_back(16, 1);
    cb_push_back(16, 1);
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
    cb_reserve_back(14, 3);
    cb_push_back(14, 3);
#else
    cb_reserve_back(4, 12);
    cb_push_back(4, 12);
#endif
    cb_pop_front(10, 3);
    clock.mark(7);
#if defined(NEMO_SUBSTEP) && !defined(MOE)
    // Marker 7 precedes the compute tail. CB12 is the final packed output.
    cb_wait_front(12, 9);
    clock.mark(5);
#endif
}
