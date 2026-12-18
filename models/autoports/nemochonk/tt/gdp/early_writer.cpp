// SPDX-License-Identifier: Apache-2.0
// Rotated B1 GDP projection. The beta/decay column arrives early on
// six workers. Release the recurrence's scalar path immediately.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t up = get_compile_time_arg_val(0);
    constexpr uint32_t down = get_compile_time_arg_val(1);
    constexpr uint32_t down_k = get_compile_time_arg_val(2);
    const uint32_t x = get_arg_val<uint32_t>(0), y = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(6);
    const uint32_t peer = get_arg_val<uint32_t>(7);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1));
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t input = pass ? 2 : 0;
        uint32_t output = pass ? 17 : 16;
        uint32_t k = pass ? down_k : 96;
        uint32_t cols = pass ? down : up;
        auto src = get_noc_addr(x, y, get_arg_val<uint32_t>(2 + 2 * pass));
        auto dst = get_noc_addr(x, y, get_arg_val<uint32_t>(3 + 2 * pass));
        cb_reserve_back(input, k);
        noc_semaphore_wait(ready, pass + 1);
        noc_async_read(src, get_write_ptr(input), k * 64);
        noc_async_read_barrier();
        cb_push_back(input, k);
        if (!pass && peer) {
            cb_wait_front(output, 1);
            noc_async_write_one_packet(get_read_ptr(output), dst + first * 64, 64);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(peer >> 16, peer & 65535, get_semaphore(5)), 1);
            cb_wait_front(output, cols);
            uint32_t after = cols - 1 - first;
            if (after) {
                noc_async_write_one_packet(get_read_ptr(output) + 64, dst + (first + 1) * 64, after * 64);
            }
            if (first) {
                noc_async_write_one_packet(get_read_ptr(output) + (1 + after) * 64, dst, first * 64);
            }
        } else {
            cb_wait_front(output, cols);
            noc_async_write_one_packet(get_read_ptr(output), dst, cols * 64);
        }
        noc_async_write_barrier();
        cb_pop_front(output, cols);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(pass ? 0 : 2)), 1);
        noc_async_atomic_barrier();
    }
}
