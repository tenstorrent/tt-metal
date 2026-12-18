// SPDX-License-Identifier: Apache-2.0
// Standalone stage check only. The fused projection kernel owns this handshake.
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    for (uint32_t i = 0; i < get_compile_time_arg_val(0); ++i) {
        uint32_t xy = get_arg_val<uint32_t>(i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(3)), 1);
    }
    noc_async_atomic_barrier();
    auto done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
    noc_semaphore_wait(done, get_compile_time_arg_val(0));
    noc_semaphore_set(done, 0);
}
