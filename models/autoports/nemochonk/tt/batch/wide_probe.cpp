// SPDX-License-Identifier: Apache-2.0
// Test-only projection stand-in. Verify the normalized input is readable on
// each row core before signaling the real boundary with preloaded partials.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr auto batch = get_compile_time_arg_val(0);
    constexpr auto mixer = get_compile_time_arg_val(1);
    constexpr auto moe = get_compile_time_arg_val(2);
    const auto worker = get_arg_val<uint32_t>(0);
    const auto x = get_arg_val<uint32_t>(1) + worker * 256;
    const auto copy = get_arg_val<uint32_t>(2) + worker * 256;
    auto addr = [](uint32_t i, uint32_t ptr) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        return get_noc_addr(xy >> 16, xy & 65535, ptr);
    };
    auto wait = [](uint32_t i, uint32_t n) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(i)), n);
    };
    auto notify = [&](uint32_t i) {
        noc_semaphore_inc(addr(0, get_semaphore(i)), 1);
        noc_async_atomic_barrier();
    };
    wait(1, 1);
    for (uint32_t r = 0; r < batch; ++r) {
        noc_async_read(addr(r, x), get_write_ptr(0) + r * 256, 256);
    }
    noc_async_read_barrier();
    for (uint32_t r = 0; r < batch; ++r) {
        noc_async_write(get_write_ptr(0) + r * 256, addr(r, copy), 256);
    }
    noc_async_write_barrier();
    if constexpr (mixer) {
        notify(2);
        if (worker == 0) {
            wait(3, 1);
            notify(4);
        }
        wait(1, 2);
    }
    notify(0);
    if constexpr (moe) {
        wait(6, 1);
        notify(7);
    }
}
