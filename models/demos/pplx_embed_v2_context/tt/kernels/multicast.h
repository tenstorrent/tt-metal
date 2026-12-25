// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Multicast of a block and of the flag that says it is there.
// A multicast with path reservation can hang the NoC when it meets another multicast further along its path (Blackhole NoC
// documentation, NOC_CMD_PATH_RESERVE). So a core starts one only when all receivers have acknowledged its previous one, and
// block and flag are one linked transaction: one reservation, and the flag stays behind the block.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

// Call before the first multicast_linked of a transaction.
FORCE_INLINE void multicast_start() {
    noc_async_write_barrier();
    // no other request of this core may start while the transaction is open
    while (!noc_cmd_buf_ready(noc_index, read_cmd_buf) || !noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
    }
}

// rect: get_noc_multicast_addr(x0, y0, x1, y1, 0). The block goes to the address it has here.
FORCE_INLINE void multicast_linked(uint32_t addr, uint32_t bytes, uint64_t rect, uint32_t receivers) {
    if (bytes) {
        noc_async_write_multicast(addr, rect | addr, bytes, receivers, true);
    }
}

// Sets the flag here and on the receivers, and closes the transaction. On return block and flag have left this core.
FORCE_INLINE void multicast_flag(uint32_t flag_addr, uint32_t value, uint64_t rect, uint32_t receivers) {
    noc_async_writes_flushed();
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_addr) = value;
    noc_semaphore_set_multicast(flag_addr, rect | flag_addr, receivers);
    noc_async_writes_flushed();
}

FORCE_INLINE void multicast_block(
    uint32_t addr, uint32_t bytes, uint32_t flag_addr, uint32_t value, uint64_t rect, uint32_t receivers) {
    multicast_start();
    multicast_linked(addr, bytes, rect, receivers);
    multicast_flag(flag_addr, value, rect, receivers);
}
