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

// The DM's reads carry the ids reserved for firmware, which neither user kernels nor DFBs take, so its barriers wait
// only for its own reads. A prefetch reads its blocks in batches, one id per batch: the DM waits once per batch,
// then credits the batch's blocks together, and with more than one id the next batch streams while it waits.
inline constexpr uint32_t kReadTrids[] = {FIRMWARE_TXN_ID_BASE, FIRMWARE_TXN_ID_BASE + 1};
inline constexpr uint32_t kMaxBatches = sizeof(kReadTrids) / sizeof(kReadTrids[0]);
static_assert(kMaxBatches == NUM_FIRMWARE_TXN_IDS, "The DM reads with every id kept for firmware");
// Caps the bytes in one batch, so the receiver is credited part of a large room before the rest of it is read. One
// block always makes a batch, however large.
inline constexpr uint32_t kMaxBatchBytes = 64 * 1024;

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

// Reads `bytes` of DRAM bank `bank_id` at `bank_offset` into this tile's L1 at `dst_l1`, with the transaction id
// last set on the read command buffer.
inline void issue_read(uint32_t bank_id, uint32_t bank_offset, uint32_t dst_l1, uint32_t bytes) {
    const uint64_t src = get_noc_addr_from_bank_id<true>(bank_id, bank_offset, noc_index);
    ncrisc_noc_fast_read<DM_DEDICATED_NOC>(noc_index, OVERLAY_RD_CMD_BUF, src, dst_l1, bytes);
}

inline void set_read_trid(uint32_t trid) { ncrisc_noc_set_transaction_id(noc_index, OVERLAY_RD_CMD_BUF, trid); }

inline bool reads_landed(uint32_t trid) { return ncrisc_noc_read_with_transaction_id_flushed(noc_index, trid); }

// Like issue_read, but returns once the bytes are in L1.
inline void read_dram_blocking(uint32_t bank_id, uint32_t bank_offset, uint32_t dst_l1, uint32_t bytes) {
    set_read_trid(kReadTrids[0]);
    issue_read(bank_id, bank_offset, dst_l1, bytes);
    while (!reads_landed(kReadTrids[0])) {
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

// Blocks read on one transaction id, not yet credited: their units, and the write cursor after them.
struct Batch {
    uint32_t trid = 0;
    uint32_t units = 0;
    uint32_t next_cursor = 0;
};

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

    // Batches in flight, oldest first, each on its own id; they are credited in the order they were read.
    Batch batches[kMaxBatches];
    uint32_t oldest = 0;
    uint32_t num_in_flight = 0;
    // Where the next block lands, and the units read but not yet credited.
    uint32_t read_cursor = pipe.cursor();
    uint32_t uncredited_units = 0;
    uint32_t block = 0;
    WAYPOINT("TPWR");
    while (block < num_blocks || num_in_flight != 0) {
        if (num_in_flight != 0 && reads_landed(batches[oldest].trid)) {
            const Batch& landed = batches[oldest];
            pipe.publish(landed.units, landed.next_cursor);
            uncredited_units -= landed.units;
            oldest = oldest + 1 == kMaxBatches ? 0 : oldest + 1;
            --num_in_flight;
        }
        if (block == num_blocks || num_in_flight == kMaxBatches) {
            continue;
        }
        // A resize's padding can put `sent` more than a ring ahead of `acked`; that is no room, not a lot.
        const uint32_t outstanding = *pipe.sent - *pipe.acked + uncredited_units;
        uint32_t room = outstanding < ring_units ? ring_units - outstanding : 0;
        const uint32_t newest =
            oldest + num_in_flight < kMaxBatches ? oldest + num_in_flight : oldest + num_in_flight - kMaxBatches;
        Batch& batch = batches[newest];
        batch.trid = kReadTrids[newest];
        batch.units = 0;
        set_read_trid(batch.trid);
        // The batch is read a segment at a time: the blocks that fit before the ring's end, the room and the batch
        // cap, taken in one step. A segment is one read when its blocks follow each other in the bank too.
        for (uint32_t batch_bytes = 0; block < num_blocks && batch_bytes < kMaxBatchBytes;) {
            const uint32_t to_end = (usable - read_cursor) / entry_bytes;
            uint32_t n = num_blocks - block;
            n = n < to_end ? n : to_end;
            const uint32_t cap = (kMaxBatchBytes - batch_bytes + entry_bytes - 1) / entry_bytes;
            n = n < cap ? n : cap;
            const uint32_t fit = room / entry_units;
            n = n < fit ? n : fit;
            // The block that reaches the last whole entry also takes the trailing gap.
            if (n == to_end && n * entry_units + gap_units > room) {
                --n;
            }
            if (n == 0) {
                break;
            }
            const uint32_t units = n * entry_units + (n == to_end ? gap_units : 0);
            const uint32_t bytes = n * entry_bytes;
            const uint32_t dst = pipe.fifo_start + read_cursor;
            if (block_stride == entry_bytes) {
                issue_read(bank_id, bank_offset, dst, bytes);
            } else {
                for (uint32_t i = 0; i < n; ++i) {
                    issue_read(bank_id, bank_offset + i * block_stride, dst + i * entry_bytes, entry_bytes);
                }
            }
            read_cursor = n == to_end ? 0 : read_cursor + bytes;
            bank_offset += n * block_stride;
            block += n;
            batch_bytes += bytes;
            room -= units;
            batch.units += units;
        }
        if (batch.units != 0) {
            batch.next_cursor = read_cursor;
            uncredited_units += batch.units;
            ++num_in_flight;
        }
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
