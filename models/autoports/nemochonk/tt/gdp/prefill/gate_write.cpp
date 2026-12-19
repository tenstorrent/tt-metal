// SPDX-License-Identifier: Apache-2.0
#include "../projection/sync.hpp"

void kernel_main() {
    const auto ring = get_write_ptr(52);
    for (uint32_t page = 0; page < 128; ++page) {
        for (uint32_t h = 0; h < 3; ++h) {
            const auto xy = get_arg_val<uint32_t>(h);
            cb_wait_front(32, 2);
            noc_async_write(get_read_ptr(32), get_noc_addr(xy >> 16, xy & 65535, ring + (page % 24) * 4096), 4096);
            noc_async_write_barrier();
            cb_pop_front(32, 2);
            // The input page is dead by the time output reaches CB52.
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(2)), 1);
        }
        noc_async_atomic_barrier();
        if (page % 2) {
            publish_panel(3, 1 + page / 2);
        }
    }
}
