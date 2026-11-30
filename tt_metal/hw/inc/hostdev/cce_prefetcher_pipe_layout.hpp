// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TL1 layout of a prefetcher pipe set whose sender and receivers are Quasar CCEs: each receiver's config
// page, the sender's per-receiver credit counters, and the sender's state block.
//
// Writes from outside the CCE (the host, another CCE) are not guaranteed to reach a hart's caches, so every word
// one agent writes and another polls sits alone on a 64 B line, and each side reaches it through the uncached alias.
//
// Receiver config page, one per receiver CCE, at the same TL1 offset on every receiver:
//   line 0 (host-written once): fifo_start_addr, fifo_size, sender_index, remote_pages_acked_addr
//   line 1 (credit line):       pages_sent, the absolute count the sender stores; the receiver polls it
//   line 2 (receiver-written):  fifo_rd_ptr, pages_acked (this receiver's own absolute ack count)
// The receiver FIFO follows the page. Every receiver's credit line is at the same offset, so the sender
// stores pages_sent to that one offset on each receiver; it does not step per receiver as a Blackhole
// sender does.
//
// Sender credit counters, at the state block's aligned_pages_sent_ptr:
//   [pages_sent block: num_receivers x kCceReceiverCreditStrideBytes]
//   [pages_acked block: num_receivers x kCceReceiverCreditStrideBytes]
// Receiver r's counters are at r x stride in each block. The sender writes pages_sent; receiver r
// stores its absolute pages_acked to remote_pages_acked_addr, which names its slot in the acked block.
// num_receivers is the one in the sender's CceSenderStateBlock.
//
// Sender state block, one per sender CCE, in its TL1. The pipe set pre-initializes one block per sender so the
// long-running Tensor prefetcher kernel can switch between several such targets across successive requests,
// resuming each one's ring-buffer write pointer (fifo_wr_ptr) where the previous request to it left off. The host
// writes the block once; the CCE kernels read fields by offsetof. fifo_wr_ptr is the only field the kernel writes
// back, and it must persist across requests to the same target.
//
// The host writes the sender's state block and counters before launch, so the sender reads them through the
// uncached alias too.
//
// Shared by host and CCE kernels; C++17. The state block is packed so its TL1 byte layout is identical on both
// sides.

#pragma once

#include <cstddef>
#include <cstdint>

namespace tt::tt_metal {

inline constexpr uint32_t kCceReceiverLineBytes = 64;
inline constexpr uint32_t kCceReceiverCreditStrideBytes = kCceReceiverLineBytes;
// pages_sent and pages_acked count FIFO bytes in these units, as a Blackhole remote CB counts
// REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE units. Page sizes and the FIFO size are multiples of it.
inline constexpr uint32_t kCceReceiverCreditUnitBytes = 16;

inline constexpr uint32_t kCceReceiverFifoStartAddrOffset = 0;
inline constexpr uint32_t kCceReceiverFifoSizeOffset = 4;
// Package CCE index of the sender, as cce_sram_address takes it.
inline constexpr uint32_t kCceReceiverSenderIndexOffset = 8;
// TL1 offset, on the sender, of this receiver's pages_acked slot.
inline constexpr uint32_t kCceReceiverRemotePagesAckedAddrOffset = 12;
inline constexpr uint32_t kCceReceiverCreditLineOffset = kCceReceiverLineBytes;
inline constexpr uint32_t kCceReceiverStateLineOffset = 2 * kCceReceiverLineBytes;
inline constexpr uint32_t kCceReceiverFifoRdPtrOffset = kCceReceiverStateLineOffset;
inline constexpr uint32_t kCceReceiverPagesAckedOffset = kCceReceiverStateLineOffset + 4;
inline constexpr uint32_t kCceReceiverConfigPageBytes = 3 * kCceReceiverLineBytes;

static_assert(kCceReceiverRemotePagesAckedAddrOffset + 4 <= kCceReceiverCreditLineOffset);
static_assert(kCceReceiverCreditLineOffset % kCceReceiverLineBytes == 0);
static_assert(kCceReceiverStateLineOffset % kCceReceiverLineBytes == 0);
static_assert(kCceReceiverPagesAckedOffset + 4 <= kCceReceiverConfigPageBytes);

// Offset of the pages_acked block from aligned_pages_sent_ptr.
constexpr uint32_t cce_receiver_sender_pages_acked_offset(uint32_t num_receivers) {
    return num_receivers * kCceReceiverCreditStrideBytes;
}

// Bytes of both counter blocks.
constexpr uint32_t cce_receiver_sender_counters_bytes(uint32_t num_receivers) {
    return 2 * num_receivers * kCceReceiverCreditStrideBytes;
}

struct CceSenderStateBlock {
    uint32_t fifo_start_addr;               // receiver buffer base
    uint32_t fifo_wr_ptr;                   // persists across requests to this target
    uint32_t receiver_cce_index_table_ptr;  // -> the receiver table below
    uint32_t aligned_pages_sent_ptr;        // per-receiver pages_sent slot base in this sender's TL1
    uint32_t remote_pages_sent_ptr;         // receivers' credit line, the same TL1 offset on every receiver
    uint32_t num_receivers;
    uint32_t fifo_size_per_receiver;
    // ----- Followed in TL1 by the receiver table -----
    // 2 * num_receivers uint32s, {receiver CCE index, 0} per receiver, appended by the caller after
    // this struct's bytes since its length is dynamic; pointed to by receiver_cce_index_table_ptr.
} __attribute__((packed));

// Total TL1 footprint of one block: the fixed struct plus the variable-length receiver table
// (2 * num_receivers uint32s).
constexpr uint32_t cce_sender_state_block_size(uint32_t num_receivers) {
    return sizeof(CceSenderStateBlock) + 2u * num_receivers * sizeof(uint32_t);
}

static_assert(kCceReceiverLineBytes == 64);
static_assert(kCceReceiverCreditStrideBytes == 64);
static_assert(kCceReceiverCreditUnitBytes == 16);
static_assert(kCceReceiverFifoStartAddrOffset == 0);
static_assert(kCceReceiverFifoSizeOffset == 4);
static_assert(kCceReceiverSenderIndexOffset == 8);
static_assert(kCceReceiverRemotePagesAckedAddrOffset == 12);
static_assert(kCceReceiverCreditLineOffset == 64);
static_assert(kCceReceiverStateLineOffset == 128);
static_assert(kCceReceiverFifoRdPtrOffset == 128);
static_assert(kCceReceiverPagesAckedOffset == 132);
static_assert(kCceReceiverConfigPageBytes == 192);
static_assert(cce_receiver_sender_pages_acked_offset(3) == 192);
static_assert(cce_receiver_sender_counters_bytes(3) == 384);

static_assert(sizeof(CceSenderStateBlock) == 7 * sizeof(uint32_t), "CceSenderStateBlock layout drift");
static_assert(offsetof(CceSenderStateBlock, fifo_start_addr) == 0);
static_assert(offsetof(CceSenderStateBlock, fifo_wr_ptr) == 4);
static_assert(offsetof(CceSenderStateBlock, receiver_cce_index_table_ptr) == 8);
static_assert(offsetof(CceSenderStateBlock, aligned_pages_sent_ptr) == 12);
static_assert(offsetof(CceSenderStateBlock, remote_pages_sent_ptr) == 16);
static_assert(offsetof(CceSenderStateBlock, num_receivers) == 20);
static_assert(offsetof(CceSenderStateBlock, fifo_size_per_receiver) == 24);
static_assert(cce_sender_state_block_size(0) == 28);
static_assert(cce_sender_state_block_size(3) == 52);

}  // namespace tt::tt_metal
