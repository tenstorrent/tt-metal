// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// One receiver per remote rank and link. The packet payload and its
// completion semaphore must reach the very same NoC destination. Forward
// only the arrival to the sender that coordinates that link's readback.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(0));
    const uint32_t chunks = get_arg_val<uint32_t>(1);
    if (chunks) {
        noc_semaphore_wait(gate, chunks);
        noc_semaphore_set(gate, 0);
        const uint32_t x = get_arg_val<uint32_t>(2);
        const uint32_t y = get_arg_val<uint32_t>(3);
        const uint32_t link = get_arg_val<uint32_t>(4);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(7 + link)), 1);
        noc_async_atomic_barrier();
    }
}
