// SPDX-License-Identifier: Apache-2.0
#include "wide.hpp"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(9);
    if constexpr (get_compile_time_arg_val(0)) {
        cb_wait_front(gamma_w, 3);
        cb_wait_front(scaler, 1);
        for (uint32_t i = 0; i < count; ++i) {
            mix();
        }
        cb_pop_front(gamma_w, 3);
        cb_pop_front(scaler, 1);
    }
    if constexpr (get_compile_time_arg_val(1)) {
        compute_kernel_hw_startup(received, res, out);
        for (uint32_t i = 0; i < count; ++i) {
            combine();
        }
    }
}
