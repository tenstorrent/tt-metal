// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Data-movement helpers of the Hy4 decode MoE program: bounded waits on values another core writes into this core's
// L1, and the timeout report to the hub's status words.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_common.hpp"

namespace hy4moe {

// Spin until *p >= need. False when HY4_SPIN_LIMIT spins passed first.
FORCE_INLINE bool wait_ge(volatile tt_l1_ptr uint32_t* p, uint32_t need) {
    for (uint32_t spin = 0; spin < HY4_SPIN_LIMIT; ++spin) {
        invalidate_l1_cache();
        if (*p >= need) {
            return true;
        }
    }
    return false;
}

// Write (my noc x, y, code) into status word `word` of the hub (scratch: 4 writable bytes of this core's L1).
inline void report(uint32_t hub_x, uint32_t hub_y, uint32_t status_addr, uint32_t word, uint32_t code, uint32_t scratch) {
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    s[0] = (static_cast<uint32_t>(my_x[noc_index]) << 24) | (static_cast<uint32_t>(my_y[noc_index]) << 16) | code;
    noc_async_write(scratch, get_noc_addr(hub_x, hub_y, status_addr + 4 * word), 4);
    noc_async_write_barrier();
}

}  // namespace hy4moe
