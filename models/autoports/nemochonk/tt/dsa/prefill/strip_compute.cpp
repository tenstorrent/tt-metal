// SPDX-License-Identifier: Apache-2.0
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tilize.h"

void kernel_main() {
    constexpr uint32_t panels = get_compile_time_arg_val(0);
    compute_kernel_hw_startup<SrcOrder::Reverse>(52, 52, 2);
    fast_tilize_init<true>(52, 96, 2);
    for (uint32_t p = 0; p < panels; ++p) {
        cb_wait_front(52, 96);
        cb_reserve_back(2, 96);
        fast_tilize_block<true>(52, 96, 2);
        cb_push_back(2, 96);
        cb_pop_front(52, 96);
    }
    fast_tilize_uninit<true>(52, 2, 96);
}
