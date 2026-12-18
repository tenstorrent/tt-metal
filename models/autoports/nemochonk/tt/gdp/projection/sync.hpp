// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// [local semaphore, expected count, destination semaphore, destination count, XY ...]
// All producers finish their writes before publishing to any receiver. Semaphores
// are used once per phase so a fast next phase cannot be erased by a late reset.
inline void await_input(uint32_t idx) {
    const uint32_t n = get_arg_val<uint32_t>(idx + 1);
    if (n) {
        const uint32_t addr = get_semaphore(get_arg_val<uint32_t>(idx));
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), n);
    }
}

inline void signal_next(uint32_t idx) {
    const uint32_t n = get_arg_val<uint32_t>(idx + 3);
    if (!n) {
        return;
    }
    const uint32_t addr = get_semaphore(get_arg_val<uint32_t>(idx + 2));
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t xy = get_arg_val<uint32_t>(idx + 4 + k);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, addr), 1);
    }
    noc_async_atomic_barrier();
}
