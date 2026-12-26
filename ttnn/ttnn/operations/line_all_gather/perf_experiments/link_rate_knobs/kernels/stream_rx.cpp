// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
// link_rate_knobs bare stream receiver (NCRISC): wait for the sender's final increment, then re-arm.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t arrival_addr = get_arg_val<uint32_t>(0);
    const uint32_t expect = get_arg_val<uint32_t>(1);
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    noc_semaphore_wait_min(arrived, expect);
    noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - expect);
    noc_async_atomic_barrier();
}
