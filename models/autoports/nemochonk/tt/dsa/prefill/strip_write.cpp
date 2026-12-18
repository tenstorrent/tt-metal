// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t panels = get_compile_time_arg_val(0);
    const auto half = get_arg_val<uint32_t>(0);
    auto done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
    for (uint32_t p = 0; p < panels; ++p) {
        cb_wait_front(2, 96);
        for (uint32_t j = 0; j < 3; ++j) {
            auto xy = get_arg_val<uint32_t>(1 + j);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(3 + half)), 1);
        }
        noc_async_atomic_barrier();
        // No consumer can acknowledge a later slot before this publisher
        // releases it. Do not reuse a slot until all three reads finish.
        noc_semaphore_wait_min(done, 3 * (p + 1));
        cb_pop_front(2, 96);
    }
}
