// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// full_packets premise bench: wait for the sender's end-of-stream increment (flushed: all data landed), re-arm.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t ctr_addr = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ctr_addr);
    while (true) {
        invalidate_l1_cache();
        if (*c >= 1) {
            break;
        }
    }
    noc_semaphore_inc(get_noc_addr(ctr_addr), 0xFFFFFFFFu);
    noc_async_atomic_barrier();
}
