// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "dense_exchange.hpp"

using namespace dense_exchange;

void kernel_main() {
    constexpr uint32_t cols = get_compile_time_arg_val(0);
    constexpr uint32_t workers = 96 / cols;
    constexpr uint32_t bytes = cols * 64;
    const auto x = get_arg_val<uint32_t>(0);
    const auto partial = get_arg_val<uint32_t>(1);
    const auto slot = get_arg_val<uint32_t>(2);
    const auto bx = get_arg_val<uint32_t>(3);
    const auto by = get_arg_val<uint32_t>(4);
    auto wait = [](uint32_t id, uint32_t n) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)), n);
    };
    cb_reserve_back(0, 96);
    wait(1, 1);
    noc_async_read(get_noc_addr(bx, by, x), get_write_ptr(0), 6144);
    noc_async_read_barrier();
    cb_push_back(0, 96);

    // Reserve the incoming W1 columns. Producers use
    // identical local CB layouts and each writes only its own slice.
    cb_reserve_back(activation, 96);
    cb_wait_front(16, cols);
    const auto dst = get_write_ptr(activation) + slot * bytes * ratio;
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(5 + i);
        noc_async_write(get_read_ptr(16), get_noc_addr(xy >> 16, xy & 65535, dst), bytes * ratio);
    }
    noc_async_write_barrier();
    cb_pop_front(16, cols);
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(5 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
    }
    noc_async_atomic_barrier();
    wait(2, workers);
    cb_push_back(activation, 96);
    cb_wait_front(result, cols);
    noc_async_write(get_read_ptr(result), get_noc_addr(bx, by, partial + slot * bytes), bytes);
    noc_async_write_barrier();
    cb_pop_front(result, cols);
    noc_semaphore_inc(get_noc_addr(bx, by, get_semaphore(0)), 1);
    noc_async_atomic_barrier();
}
