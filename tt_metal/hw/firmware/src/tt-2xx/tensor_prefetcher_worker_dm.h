// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The loop that the DM firmware runs on DM TENSOR_PREFETCHER_WORKER_DM of every worker instead of the
// subordinate kernel loop, when the host builds the firmware with that define (TT_METAL_TENSOR_PREFETCHER_WORKER_DM).
// The host never enables that DM in a launch, so DM0 never sends it a go; the DM reports DONE once at boot, so
// DM0's wait for every DM passes it on each launch, and from then on it serves commands from the ring at
// MEM_TENSOR_PREFETCHER_WORKER_BASE (hostdev/tensor_prefetcher_worker.h) for as long as the firmware runs.

#if defined(TENSOR_PREFETCHER_WORKER_DM)

#include <cstddef>
#include <cstdint>

#include "hostdev/remote_dfb_config_layout.h"
#include "hostdev/tensor_prefetcher_worker.h"
#include "internal/dataflow/dataflow_api_addrgen.h"
#include "internal/tt-2xx/dataflow_buffer/dataflow_buffer_config.h"

#if defined(NOC_API_V1)
#error "The Tensor prefetcher worker DM needs a command buffer of its own: NoC API v1 shares them between DMs"
#endif

namespace tensor_prefetcher_worker_dm {

namespace tpw = tt::tt_metal::tensor_prefetcher_worker;

static_assert(TENSOR_PREFETCHER_WORKER_DM == tpw::kWorkerDm, "The host and the firmware must name the same DM");
static_assert(tpw::kRegionBytes == MEM_TENSOR_PREFETCHER_WORKER_SIZE, "dev_mem_map.h sizes the region for this");

// The DM's reads carry the top id of the user range [0, USER_TXN_ID_MAX], which no DFB uses (their pool starts at
// DFB_TXN_ID_BASE). Not yet taken out of the user range: a user kernel that tags reads with it would share the
// count of outstanding reads with this DM.
inline constexpr uint32_t kReadTrid = USER_TXN_ID_MAX;

inline volatile tt_l1_ptr uint32_t* region_word(uint32_t offset) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
        MEM_TENSOR_PREFETCHER_WORKER_BASE + offset + MEM_L1_UNCACHED_BASE);
}

inline uint32_t command_word(uint32_t slot_offset, uint32_t field_offset) {
    return *region_word(slot_offset + field_offset);
}

inline volatile tt_l1_ptr uint32_t* uncached_word(uint32_t l1_addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1_addr + MEM_L1_UNCACHED_BASE);
}

// Runs before the DM reports DONE at boot, so the host sees the service running once the device is open. A terminate
// word or count left in L1 by an earlier firmware run is stale: the ring starts empty at whatever count it holds.
inline void boot() {
    *region_word(tpw::kTerminateOffset) = 0;
    *region_word(tpw::kCmdRdOffset) = *region_word(tpw::kCmdWrOffset);
    *region_word(tpw::kStateOffset) = tpw::kServiceRunning;
}

// Reads `bytes` of DRAM bank `bank_id` at `bank_offset` into this tile's L1 at `dst_l1`, and returns once they are
// in L1.
inline void read_dram_blocking(uint32_t bank_id, uint32_t bank_offset, uint32_t dst_l1, uint32_t bytes) {
    const uint64_t src = get_noc_addr_from_bank_id<true>(bank_id, bank_offset, noc_index);
    ncrisc_noc_fast_read<DM_DEDICATED_NOC>(noc_index, OVERLAY_RD_CMD_BUF, src, dst_l1, bytes);
    while (!noc_cmd_buf_ready(noc_index, OVERLAY_RD_CMD_BUF)) {
    }
    while (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, kReadTrid)) {
    }
}

inline void read_dram(uint32_t slot) {
    read_dram_blocking(
        command_word(slot, offsetof(tpw::Command, bank_id)),
        command_word(slot, offsetof(tpw::Command, bank_offset)),
        command_word(slot, offsetof(tpw::Command, dst_l1)),
        command_word(slot, offsetof(tpw::Command, bytes)));
}

// The one-receiver sender page of a pipe this DM fills (remote_dfb_config_layout.h): its credit words, and the
// receiver's SENT counter on this tile's receiver page. This DM is the only writer of the SENT counters and the
// cursor, so it publishes absolute counts with plain stores; the receiver's acks arrive as NoC atomics on `acked`.
struct SenderPage {
    volatile tt_l1_ptr uint32_t* cfg;
    volatile tt_l1_ptr uint32_t* sent;
    volatile tt_l1_ptr uint32_t* acked;
    volatile tt_l1_ptr uint32_t* receiver_sent;
    uint32_t fifo_start;
    uint32_t ring_bytes;

    explicit SenderPage(uint32_t page) :
        cfg(uncached_word(page)),
        sent(uncached_word(page + cfg[PREFETCHER_PIPE_CFG_PAGES_SENT_OFFSET])),
        acked(uncached_word(page + cfg[PREFETCHER_PIPE_CFG_PAGES_ACKED_OFFSET])),
        receiver_sent(uncached_word(page + cfg[PREFETCHER_PIPE_CFG_PEER_COUNTER_OFFSET])),
        fifo_start(cfg[REMOTE_DFB_CFG_FIFO_START]),
        ring_bytes(cfg[REMOTE_DFB_CFG_FIFO_SIZE]) {}

    uint32_t cursor() const { return sent[PREFETCHER_PIPE_SLOT_WR_OFFSET_WORD]; }

    // Credits `units` more to the receiver, with the write cursor moved to `next_cursor`. The local count first:
    // the receiver can ack only what it was credited, so `acked` never passes `sent`.
    void publish(uint32_t units, uint32_t next_cursor) {
        const uint32_t total = *sent + units;
        sent[PREFETCHER_PIPE_SLOT_WR_OFFSET_WORD] = next_cursor;
        *sent = total;
        *receiver_sent = total;
    }
};

// The device PrefetcherPipe's sender resize (resize_sender_interface): moves the cursor onto the new entry grid, or
// to the ring base when no whole entry fits before the end, and credits the skipped bytes as padding.
inline void resize(SenderPage& pipe, uint32_t entry_bytes) {
    const uint32_t cur = pipe.cursor();
    const uint32_t usable = pipe.ring_bytes - pipe.ring_bytes % entry_bytes;
    uint32_t next = (cur + entry_bytes - 1) / entry_bytes * entry_bytes;
    uint32_t pad_bytes = next - cur;
    if (next >= usable) {
        next = 0;
        pad_bytes = pipe.ring_bytes - cur;
    }
    pipe.publish(pad_bytes / L1_ALIGNMENT, next);
    pipe.cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE] = entry_bytes;
}

inline void prefetch(uint32_t slot) {
    SenderPage pipe(command_word(slot, offsetof(tpw::Command, sender_page)));
    const uint32_t bank_id = command_word(slot, offsetof(tpw::Command, bank_id));
    const uint32_t entry_bytes = command_word(slot, offsetof(tpw::Command, bytes));
    const uint32_t num_blocks = command_word(slot, offsetof(tpw::Command, num_blocks));
    const uint32_t block_stride = command_word(slot, offsetof(tpw::Command, block_stride));
    uint32_t bank_offset = command_word(slot, offsetof(tpw::Command, bank_offset));
    if (pipe.cfg[PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE] != entry_bytes) {
        resize(pipe, entry_bytes);
    }
    const uint32_t ring_units = pipe.ring_bytes / L1_ALIGNMENT;
    const uint32_t usable = pipe.ring_bytes - pipe.ring_bytes % entry_bytes;
    // Entries never straddle the end: the one that reaches the last whole entry also credits the trailing gap.
    const uint32_t gap_units = (pipe.ring_bytes - usable) / L1_ALIGNMENT;
    const uint32_t entry_units = entry_bytes / L1_ALIGNMENT;
    for (uint32_t block = 0; block < num_blocks; ++block) {
        const uint32_t wr = pipe.cursor();
        const uint32_t units = entry_units + (wr + entry_bytes >= usable ? gap_units : 0);
        WAYPOINT("TPWA");
        while (true) {
            // A resize's padding can put `sent` more than a ring ahead of `acked`; that is no room, not a lot.
            const uint32_t outstanding = *pipe.sent - *pipe.acked;
            if (outstanding < ring_units && ring_units - outstanding >= units) {
                break;
            }
        }
        WAYPOINT("TPWR");
        read_dram_blocking(bank_id, bank_offset, pipe.fifo_start + wr, entry_bytes);
        uint32_t next = wr + units * L1_ALIGNMENT;
        if (next >= pipe.ring_bytes) {
            next -= pipe.ring_bytes;
        }
        pipe.publish(units, next);
        bank_offset += block_stride;
    }
}

inline void drain(uint32_t slot) {
    const SenderPage pipe(command_word(slot, offsetof(tpw::Command, sender_page)));
    WAYPOINT("TPWD");
    while (*pipe.acked != *pipe.sent) {
    }
}

[[noreturn]] inline void park() {
    *region_word(tpw::kStateOffset) = tpw::kServiceParked;
    WAYPOINT("TPWP");
    while (true) {
        asm volatile("nop; nop; nop; nop; nop");
    }
}

[[noreturn]] inline void serve() {
    ncrisc_noc_set_transaction_id(noc_index, OVERLAY_RD_CMD_BUF, kReadTrid);
    uint32_t done = *region_word(tpw::kCmdRdOffset);
    while (true) {
        WAYPOINT("TPWW");
        while (*region_word(tpw::kCmdWrOffset) == done) {
            if (*region_word(tpw::kTerminateOffset) != 0) {
                park();
            }
        }
        WAYPOINT("TPWR");
        const uint32_t slot = tpw::cmd_slot_offset(done);
        switch (command_word(slot, offsetof(tpw::Command, opcode))) {
            case tpw::kOpReadDram: read_dram(slot); break;
            case tpw::kOpPrefetch: prefetch(slot); break;
            case tpw::kOpDrain: drain(slot); break;
            case tpw::kOpNop:
            default: break;
        }
        ++done;
        *region_word(tpw::kCmdRdOffset) = done;
    }
}

}  // namespace tensor_prefetcher_worker_dm

#endif  // defined(TENSOR_PREFETCHER_WORKER_DM)
