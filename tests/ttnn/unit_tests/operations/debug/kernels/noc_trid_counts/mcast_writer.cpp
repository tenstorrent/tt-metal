// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Non-posted multicasts to a rectangle of cores on this kernel's NOC, one with transaction ID 0 and one
// with the last ID. The NIU adds one to an ID's count for the request and takes one off per destination
// ack, so each leaves its ID's count at 1 - num_dests.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_start = get_arg_val<uint32_t>(0);
    const uint32_t y_start = get_arg_val<uint32_t>(1);
    const uint32_t x_end = get_arg_val<uint32_t>(2);
    const uint32_t y_end = get_arg_val<uint32_t>(3);
    const uint32_t num_dests = get_arg_val<uint32_t>(4);

    const uint32_t addr = get_write_ptr(tt::CBIndex::c_0);
    const uint64_t dst = get_noc_multicast_addr(x_start, y_start, x_end, y_end, addr);
    const uint32_t trids[] = {0, NOC_MAX_TRANSACTION_ID};
    for (uint32_t trid : trids) {
        noc_async_write_set_trid(trid);
        noc_async_write_multicast(addr, dst, 16, num_dests);
        noc_async_write_barrier();
    }
    noc_async_write_set_trid(0);
}
