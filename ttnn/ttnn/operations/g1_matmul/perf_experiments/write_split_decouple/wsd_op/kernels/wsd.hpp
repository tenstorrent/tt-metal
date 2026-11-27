// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// write_split_decouple (perf bake-off, isolated): the writer (BRISC) issues BOTH NoCs' output writes itself, so the
// reader takes no part in the output stream (no post / serve / done hand-off, no lockstep).
//
// Raw NoC API (not the dataflow helpers / plain noc_async_write) because the write goes out on the OTHER RISC's NoC:
//  - BRISC on NoC0 uses NoC0's command buffer WSD_NOC0_CMD_BUF. In dedicated NoC mode NoC0's buffers belong to NCRISC,
//    which on a plain R1 / R1d walk uses only its read buffer (NCRISC_RD_CMD_BUF) -- so this is legal only on walks
//    whose reader issues no NoC0 writes / atomics (host gate).
//  - BRISC's software write counters for NoC0 are not synchronized with the NIU (firmware inits only noc_index), so
//    every write of this path carries a transaction id (WSD_TRID, unused by the reader's read trids) and the flush /
//    barrier poll the NIU's per-trid counters (NIU_MST_WRITE_REQS_OUTGOING_ID / NIU_MST_REQS_OUTSTANDING_ID).
//  - each NoC addresses the bank through ITS OWN endpoint (get_noc_addr(page, 0, noc)): SYS-1419.
// GM_WSD_BOTH: 1 static ownership (tail_split::reader_owns_page: the same pages NoC0 carries today);
//              2 join-shortest-queue: per tile, NoC0 iff its outstanding (unacked) trid count + GM_WSD_BIAS < NoC1's.
//              3 cmd-buffer readiness: NoC1 when its command buffer is free, else NoC0 when free, else spin.
#pragma once
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

#ifndef GM_WSD_BOTH
#define GM_WSD_BOTH 0
#endif
#ifndef GM_WSD_BIAS
#define GM_WSD_BIAS 0
#endif
#ifndef WSD_TRID
#define WSD_TRID 15
#endif
#ifndef WSD_NOC0_CMD_BUF
#define WSD_NOC0_CMD_BUF 0
#endif

namespace wsd {
constexpr uint8_t noc_own = 1;    // BRISC's dedicated NoC
constexpr uint8_t noc_other = 0;  // NCRISC's

FORCE_INLINE uint32_t outstanding(uint8_t noc) {
    return NOC_STATUS_READ_REG(noc, NIU_MST_REQS_OUTSTANDING_ID(WSD_TRID));
}

// Issue one tile write on `noc` (its own endpoint), tagged WSD_TRID.
FORCE_INLINE void write_on(uint8_t noc, uint32_t l1, uint64_t dst, uint32_t bytes) {
    const uint8_t cmd_buf = noc == noc_own ? (uint8_t)write_cmd_buf : (uint8_t)WSD_NOC0_CMD_BUF;
    noc_async_write_one_packet_with_trid(l1, dst, bytes, WSD_TRID, cmd_buf, noc);
}

FORCE_INLINE bool cmd_ready(uint8_t noc) {
    return noc_cmd_buf_ready(noc, noc == noc_own ? (uint32_t)write_cmd_buf : (uint32_t)WSD_NOC0_CMD_BUF);
}

// Pick the NoC for page `page` (static: `to_noc0`).
FORCE_INLINE uint8_t pick(bool to_noc0) {
    if constexpr (GM_WSD_BOTH == 1) {
        return to_noc0 ? noc_other : noc_own;
    } else if constexpr (GM_WSD_BOTH == 2) {
        return (outstanding(noc_other) + GM_WSD_BIAS < outstanding(noc_own)) ? noc_other : noc_own;
    } else {
        while (true) {
            if (cmd_ready(noc_own)) {
                return noc_own;
            }
            if (cmd_ready(noc_other)) {
                return noc_other;
            }
        }
    }
}

// Every write of both NoCs has left L1 (the CB slot may be reused).
FORCE_INLINE void flushed() {
    while (!noc_cmd_buf_ready(noc_own, write_cmd_buf));
    while (!noc_cmd_buf_ready(noc_other, WSD_NOC0_CMD_BUF));
    while (!ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_own, WSD_TRID));
    while (!ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_other, WSD_TRID));
    invalidate_l1_cache();
}

// Every write acked (kernel end); clear the packet tags this path left on the command buffers.
FORCE_INLINE void barrier() {
    flushed();
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_own, WSD_TRID));
    while (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_other, WSD_TRID));
    NOC_CMD_BUF_WRITE_REG(noc_own, write_cmd_buf, NOC_PACKET_TAG, 0);
    NOC_CMD_BUF_WRITE_REG(noc_other, WSD_NOC0_CMD_BUF, NOC_PACKET_TAG, 0);
}
}  // namespace wsd

// ---- (a) / (c): the multi-slot post ring (GM_WSD_RING slots) -------------------------------------------------------
// The writer posts batch after batch into a ring of mailbox slots (raw L1 of the GM_WSD_MB_CB scratch CB: l1, trow,
// col, rows|cols per slot) and retires (flush its own share by trid, wait the reader's `done`, pop) the OLDEST batch
// only when it must: the ring / output CB is full, or opportunistically when the reader already served it. The reader
// serves slot (served % ring). Posts / done stay the zero-initialized TAIL_SEM_POST / TAIL_SEM_DONE semaphores.
// GM_WSD_OWN: 0 = the reader's pages are tail_split::reader_owns_page (today's ownership); 1 = whole batches: the
// reader owns batch q (q = the core's batch index) iff the Bresenham pattern at TAIL_NC_PCT selects q + skew; batches
// the reader does not own are not posted at all.
#ifndef GM_WSD_RING
#define GM_WSD_RING 0
#endif
#ifndef GM_WSD_OWN
#define GM_WSD_OWN 0
#endif
#ifndef WSD_RING_TRID0
#define WSD_RING_TRID0 8  // ring slot i's writer share: trid WSD_RING_TRID0 + i (on the writer's own NoC)
#endif
namespace wsd {
constexpr uint32_t ring = GM_WSD_RING;
struct Slot {
    uint32_t l1;
    uint32_t trow;
    uint32_t col;
    uint32_t dim;
};
FORCE_INLINE volatile tt_l1_ptr Slot* slot_at(uint32_t base, uint32_t i) {
    return reinterpret_cast<volatile tt_l1_ptr Slot*>(base) + i;
}
FORCE_INLINE bool reader_owns_batch(uint32_t q, uint32_t skew) {
    const uint32_t t = q + skew;
    return ((t + 1) * TAIL_NC_PCT) / 100 != (t * TAIL_NC_PCT) / 100;
}
}  // namespace wsd
