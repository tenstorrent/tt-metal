// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One non-posted multicast to a rectangle of cores. The NIU adds one to the ID 0 count for the
// request and takes one off per destination ack, so it leaves that count 1 - num_dests.

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t x_start = get_arg_val<uint32_t>(0);
    const uint32_t y_start = get_arg_val<uint32_t>(1);
    const uint32_t x_end = get_arg_val<uint32_t>(2);
    const uint32_t y_end = get_arg_val<uint32_t>(3);
    const uint32_t num_dests = get_arg_val<uint32_t>(4);

    const uint32_t addr = get_write_ptr(tt::CBIndex::c_0);
    noc_async_write_multicast(addr, get_noc_multicast_addr(x_start, y_start, x_end, y_end, addr), 16, num_dests);
    noc_async_write_barrier();
}
