// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Test only (tests/test_x4q_transport.py): on a landing core, wait (bounded) until the arrival counter of the op
// that lands here has reached `need`, stamp the wall clock and take the count off again (an atomic on itself), so
// that the next launch starts from zero. A wait that runs out leaves 0xE2 << 24 | what was seen in the status word.
//
// Runtime args: counter address, need, stamp word address, status word address.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifndef X4Q_WATCH_LIMIT
#define X4Q_WATCH_LIMIT 30000000u
#endif

void kernel_main() {
    const uint32_t counter_address = get_arg_val<uint32_t>(0);
    const uint32_t need = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counter_address);
    volatile tt_l1_ptr uint32_t* stamp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(2));
    volatile tt_l1_ptr uint32_t* status = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    if (need == 0) {
        return;
    }
    uint32_t seen = 0;
    for (uint32_t polls = 0; polls < X4Q_WATCH_LIMIT; ++polls) {
        invalidate_l1_cache();
        seen = counter[0];
        if (seen >= need) {
            stamp[0] = get_timestamp_32b();
            noc_semaphore_inc(get_noc_addr(counter_address), 0u - need);
            noc_async_atomic_barrier();
            return;
        }
    }
    status[0] = (0xE2u << 24) | (seen & 0xFFFFFFu);
}
