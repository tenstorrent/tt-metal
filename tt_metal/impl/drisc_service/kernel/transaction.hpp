// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "api/alignment.h"
#include "kernel_utils.hpp"

// One transaction = one arena extent + one in-flight read or write leg.
// Padded to a power of two (64 B) so `transactions[trid]` compiles to a 1-cycle shift instead of `mul`.
struct alignas(64) Transaction {
    abi::NocEndpoint dst;
    uint32_t l1_addr;
    uint32_t payload_bytes;        // what the read and write legs move, at most CHUNK_SIZE
    uint32_t alloc_bytes;          // what the arena charged, released on retire
    uint32_t posted_sent_target;   // NIU_MST_POSTED_WR_REQ_SENT target once all packets depart L1
    uint32_t stream_sent_l1_addr;  // receiver SENT credit L1 address (decoupled from StreamState for pipelining)
    uint32_t stream_blocks;        // blocks/units coalesced into this stream transaction (MoE scatter: 1 per receiver)
    uint32_t scatter_blk_bytes;    // per-receiver slice size in bytes when stream_fan > 1
    uint16_t scatter_xy[4];        // receiver NoC XY coords for scatter group (decoupled from StreamState)
    uint8_t client_slot;
    uint8_t stream_recv;           // 0xFF = non-stream; 0..7 = CMD_STREAM first receiver index (posted write + SENT)
    uint8_t stream_fan;            // 0/1 = single-receiver; 2..4 = contiguous scatter across stream_fan receivers
    uint8_t scatter_idx;           // next receiver [0..stream_fan) to write if NIU cmd buf stalled mid-scatter
    uint8_t stream_noc;            // NIU index (0 or 1) for CMD_STREAM posted writes & SENT atomics
    bool last_of_cmd;
    bool dma_read_pending;         // a DMA read leg that has not landed
    bool noc_read_pending;         // a NoC read leg that has not landed
    bool dma_write;                // GDDR DMA write leg, addressed as a bank offset; else a TRID-tagged NOC write
    uint8_t krow_rows;             // 0 = not KRowMajor scatter; 1..255 = KRowMajor multi-receiver row count
    uint8_t krow_row_idx;          // next row [0..krow_rows) if NIU cmd buf stalled mid-KRowMajor scatter
};
static_assert(sizeof(Transaction) == 64, "Transaction must be power-of-two sized for shift indexing");

constexpr uint32_t MAX_INFLIGHT_TRANSACTIONS = 8;
static_assert(is_power_of_2(MAX_INFLIGHT_TRANSACTIONS));
// Each transaction has at most one DMA request in flight, so a DMA stream
// never holds more than this many and issue never waits for room.
static_assert(MAX_INFLIGHT_TRANSACTIONS <= experimental::kMaxOutstandingWrites);

// Cursors over the in-flight transactions, as three free-running counts:
// retired <= writes_issued <= accepted. [writes_issued, accepted) are reading,
// [retired, writes_issued) are writing; each phase advances oldest-first. The
// counts wrap at 2^32, so they are compared with != and subtracted, never with <.
class TransactionRing {
public:
    bool full() const { return accepted_ - retired_ == MAX_INFLIGHT_TRANSACTIONS; }
    bool has_reading() const { return writes_issued_ != accepted_; }
    bool has_writing() const { return retired_ != writes_issued_; }

    // Claims the next slot and returns its index, the TRID for its NOC traffic.
    // Call only when !full().
    uint32_t claim_trid() { return accepted_++ & (MAX_INFLIGHT_TRANSACTIONS - 1); }

    uint32_t oldest_reading_trid() const { return writes_issued_ & (MAX_INFLIGHT_TRANSACTIONS - 1); }
    uint32_t oldest_writing_trid() const { return retired_ & (MAX_INFLIGHT_TRANSACTIONS - 1); }

    // Bytes of the oldest reading transaction's write already handed to the
    // NIU; nonzero while that write is partly issued.
    uint32_t write_issued_bytes() const { return issued_bytes_; }
    void add_write_issued_bytes(uint32_t bytes) { issued_bytes_ += bytes; }
    void reset_write_issued_bytes() { issued_bytes_ = 0; }
    void mark_write_issued() {
        issued_bytes_ = 0;
        ++writes_issued_;
    }
    void retire() { ++retired_; }

private:
    uint32_t accepted_ = 0;
    uint32_t writes_issued_ = 0;
    uint32_t retired_ = 0;
    uint32_t issued_bytes_ = 0;
};
