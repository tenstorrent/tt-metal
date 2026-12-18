// SPDX-License-Identifier: Apache-2.0
#include "noc.hpp"

void kernel_main() {
    constexpr uint32_t groups = get_compile_time_arg_val(0);
    for (uint32_t i = 0; i < groups; ++i) {
        dsa::signal(get_arg_val<uint32_t>(i), 3);
    }
    noc_async_atomic_barrier();
    dsa::wait_for(4, 8 * groups);
}
