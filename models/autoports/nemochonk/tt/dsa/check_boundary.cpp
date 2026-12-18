// SPDX-License-Identifier: Apache-2.0
#include "noc.hpp"

void kernel_main() {
    dsa::signal(get_arg_val<uint32_t>(0), 3);
    noc_async_atomic_barrier();
    dsa::wait_for(4, 8);
}
