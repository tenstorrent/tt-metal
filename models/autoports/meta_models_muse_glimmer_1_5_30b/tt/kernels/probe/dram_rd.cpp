// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// Probe: one sequential DRAM stream into an L1 window. Args: noc xy of the DRAM endpoint (0 = the bank's default),
// bank, address, bursts, burst bytes, window (bursts in flight), L1 base, vc, result address, start time sync sem.
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    const uint32_t xy = get_arg_val<uint32_t>(0), bank = get_arg_val<uint32_t>(1), addr = get_arg_val<uint32_t>(2);
    const uint32_t n = get_arg_val<uint32_t>(3), burst = get_arg_val<uint32_t>(4), win = get_arg_val<uint32_t>(5);
    const uint32_t l1 = get_arg_val<uint32_t>(6), vc = get_arg_val<uint32_t>(7), res = get_arg_val<uint32_t>(8);
    uint64_t base = get_noc_addr_from_bank_id<true>(bank, 0);
    volatile tt_l1_ptr uint32_t* r = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(res);
    r[2] = static_cast<uint32_t>(base >> 32);
    if (xy) {
        base = get_noc_addr(xy & 0xFF, xy >> 8, 0);
    }
    r[3] = static_cast<uint32_t>(base >> 32);
    noc_async_read_one_packet_set_state<true>(base, burst, vc);
    const uint64_t t0 = get_timestamp();
    uint32_t issue = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t trid = 1 + (i % win);
        if (i >= win) {
            noc_async_read_barrier_with_trid(trid);
        }
        noc_async_read_set_trid(trid);
        noc_async_read_one_packet_with_state_with_trid<false, false>(base, addr + i * burst, l1 + (i % win) * burst, trid);
    }
    noc_async_read_barrier();
    for (uint32_t k = 1; k <= win; ++k) {
        noc_async_read_barrier_with_trid(k);
    }
    const uint64_t t1 = get_timestamp();
    r[0] = static_cast<uint32_t>(t0);
    r[1] = static_cast<uint32_t>(t1);
    noc_async_read_set_trid(0);
}
