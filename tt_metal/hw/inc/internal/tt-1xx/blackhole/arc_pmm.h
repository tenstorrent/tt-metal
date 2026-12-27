// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "hostdev/device_events.h"
#include "internal/risc_attribs.h"
#include "noc_nonblocking_api.h"

// Prepares in `message` the PMM message announcing the tile event record at record_addr, which the caller then writes
// (4 bytes) to arc_pmm_message_addr on ARC (arc_noc_x, arc_noc_y) over `noc`. The caller writes the record first, magic
// last. Returns false, preparing nothing, when `noc` has coordinate translation off: ARC then takes no record, and on
// NOC1 is not at (arc_noc_x, arc_noc_y).
// All RISCs of a tile share its PMM mailbox word, and a second message replaces the first until ARC takes it, so only
// one RISC of a tile may send. The write must go through a command buffer no other RISC is using, and not between a
// set_state and the with_state writes that rely on it.
template <uint32_t record_addr>
inline __attribute__((always_inline)) bool arc_pmm_prepare_message(uint32_t noc, volatile tt_l1_ptr uint32_t* message) {
    static_assert(arc_pmm_record_addr_fits(record_addr));
    if (((NOC_CMD_BUF_READ_REG(noc, 0, NOC_CFG(NIU_CFG_0)) >> NIU_CFG_0_NOC_ID_TRANSLATE_EN) & 0x1) == 0) {
        return false;
    }
    // The PMM picks the mailbox word by the NOC0 x, y in the message, whichever NOC carries it.
    const uint32_t node_id = NOC_CMD_BUF_READ_REG(0, 0, NOC_NODE_ID);
    *message = arc_pmm_record_message(
        node_id & NOC_NODE_ID_MASK, (node_id >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK, record_addr);
    // The record and the message are this core's L1 stores, which land in order: reading the message back and fencing
    // makes both visible to the NoC.
    (void)*message;
    asm volatile("fence" ::: "memory");
    return true;
}
