// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t up_cols = get_compile_time_arg_val(0);
    constexpr uint32_t down_cols = get_compile_time_arg_val(1);
    constexpr uint32_t down_k = get_compile_time_arg_val(2);
    const uint32_t bx = get_arg_val<uint32_t>(0);
    const uint32_t by = get_arg_val<uint32_t>(1);
    for (uint32_t pass = 0; pass < 2; ++pass) {
        uint32_t cols = pass ? down_cols : up_cols;
        uint32_t k_tiles = pass ? down_k : 96;
        uint32_t input = pass ? 2 : 0;
        uint32_t output = pass ? 17 : 16;
        uint32_t src = get_arg_val<uint32_t>(2 + 2 * pass);
        uint32_t dst = get_arg_val<uint32_t>(3 + 2 * pass);
        cb_reserve_back(input, k_tiles);
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), pass + 1);
#ifdef INDEXER
        const uint32_t idx = get_arg_val<uint32_t>(6);
        if (pass == 0 && idx == 0) {
            const uint32_t xy = get_arg_val<uint32_t>(7);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
            noc_async_atomic_barrier();
        }
        if (pass == 0 && idx >= 16 && idx < 22) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
        }
#endif
        noc_async_read(get_noc_addr(bx, by, src), get_write_ptr(input), 64 * k_tiles);
        noc_async_read_barrier();
        cb_push_back(input, k_tiles);
        cb_wait_front(output, cols);
        noc_async_write(get_read_ptr(output), get_noc_addr(bx, by, dst), 64 * cols);
        noc_async_write_barrier();
        cb_pop_front(output, cols);
#ifdef INDEXER
        if (pass == 0 && idx >= 22) {
            const uint32_t xy = get_arg_val<uint32_t>(8);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
        } else
#endif
        {
            noc_semaphore_inc(get_noc_addr(bx, by, get_semaphore(pass ? 0 : 2)), 1);
        }
        noc_async_atomic_barrier();
    }
}
