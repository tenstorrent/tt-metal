// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    const uint32_t gamma = get_arg_val<uint32_t>(0);
    const uint32_t recv = get_arg_val<uint32_t>(1);
    const uint32_t sem = get_arg_val<uint32_t>(2);
    constexpr auto args = TensorAccessorArgs<1>();
    const auto src = TensorAccessor(args, gamma, 6144);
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
    for (uint32_t i = 0; i < workers; ++i) {
        const auto xy = get_arg_val<uint32_t>(3 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(1)), 1);
    }
    noc_async_atomic_barrier();
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    noc_semaphore_wait_min(ready, 4);
    noc_semaphore_set(ready, 0);
    cb_reserve_back(4, 12);
    noc_async_read(get_noc_addr(recv), get_write_ptr(4), 24576);
    noc_async_read_barrier();
    cb_push_back(4, 12);
    cb_pop_front(10, 3);
}
