// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// PrefetcherPipe sender helpers for a CCE whose receivers are other CCEs: the sender half of
// experimental/cce_prefetcher_pipe.h, which holds the receiver half and the FIFO arithmetic both share.
// The sender state block it reads is in hostdev/cce_prefetcher_pipe_layout.hpp.

#pragma once

#include <stdint.h>

#include "internal/risc_attribs.h"

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DRISC)

#include "experimental/cce_hart.h"
#include "experimental/cce_prefetcher_pipe.h"
#include "hostdev/cce_prefetcher_pipe_layout.hpp"

namespace experimental::cce_prefetcher_pipe {

inline constexpr uint32_t kCreditStrideWords = tt::tt_metal::kCceReceiverCreditStrideBytes / sizeof(uint32_t);

struct Sender {
    uint32_t state_addr;
    uint32_t fifo_start_addr;
    uint32_t fifo_size;
    uint32_t fifo_limit_page_aligned;
    uint32_t fifo_wr_ptr;
    uint32_t num_receivers;
    // Offset of the credit line, the same on every receiver.
    uint32_t remote_pages_sent_addr;
    // Receiver r's counters are kCreditStrideWords * r words in.
    volatile uint32_t* pages_sent;
    volatile uint32_t* pages_acked;
    // {receiver CCE index, 0} per receiver.
    volatile uint32_t* receiver_table;
    // The receiver with the least free space at the last min_free, so a caller can report whose acks it waited on.
    uint32_t slowest_receiver;
    // The free credit units at the last min_free.
    uint32_t last_min_free_units;
};

// Word `field_offset` of a sender state block. Word accesses, not the packed struct's, which the compiler
// may split into byte accesses.
FORCE_INLINE volatile uint32_t* state_block_word(uint32_t state_addr, uint32_t field_offset) {
    return cce_hart::own_tl1_words(state_addr + field_offset);
}

// Loads the sender state block the host wrote at `state_addr`. Call resize_sender before the first write.
FORCE_INLINE Sender sender_init(uint32_t state_addr) {
    using tt::tt_metal::CceSenderStateBlock;
    Sender sender;
    sender.state_addr = state_addr;
    sender.fifo_start_addr = *state_block_word(state_addr, offsetof(CceSenderStateBlock, fifo_start_addr));
    sender.fifo_size = *state_block_word(state_addr, offsetof(CceSenderStateBlock, fifo_size_per_receiver));
    sender.fifo_limit_page_aligned = sender.fifo_start_addr + sender.fifo_size;
    sender.fifo_wr_ptr = *state_block_word(state_addr, offsetof(CceSenderStateBlock, fifo_wr_ptr));
    sender.num_receivers = *state_block_word(state_addr, offsetof(CceSenderStateBlock, num_receivers));
    sender.remote_pages_sent_addr = *state_block_word(state_addr, offsetof(CceSenderStateBlock, remote_pages_sent_ptr));
    const uint32_t pages_sent_addr =
        *state_block_word(state_addr, offsetof(CceSenderStateBlock, aligned_pages_sent_ptr));
    sender.pages_sent = cce_hart::own_tl1_words(pages_sent_addr);
    sender.pages_acked = cce_hart::own_tl1_words(
        pages_sent_addr + tt::tt_metal::cce_receiver_sender_pages_acked_offset(sender.num_receivers));
    sender.receiver_table = cce_hart::own_tl1_words(
        *state_block_word(state_addr, offsetof(CceSenderStateBlock, receiver_cce_index_table_ptr)));
    sender.slowest_receiver = 0;
    sender.last_min_free_units = 0;
    return sender;
}

FORCE_INLINE uint32_t receiver_cce_index(const Sender& sender, uint32_t receiver) {
    return sender.receiver_table[2 * receiver];
}

FORCE_INLINE uint32_t sender_credit_units(const Sender& sender, uint32_t bytes) {
    return fifo_credit_units(
        sender.fifo_wr_ptr, bytes, sender.fifo_start_addr, sender.fifo_size, sender.fifo_limit_page_aligned);
}

FORCE_INLINE uint32_t receiver_pages_sent(const Sender& sender, uint32_t receiver) {
    return sender.pages_sent[kCreditStrideWords * receiver];
}

FORCE_INLINE uint32_t receiver_pages_acked(const Sender& sender, uint32_t receiver) {
    return sender.pages_acked[kCreditStrideWords * receiver];
}

// Free credit units at the most backed-up receiver, without waiting, and that receiver in slowest_receiver. The
// result is also kept in last_min_free_units.
// Clamped, because resize padding can credit past a free-space check. The fence keeps the next FIFO stores
// behind the ack reads.
FORCE_INLINE uint32_t min_free(Sender& sender) {
    const uint32_t ring_units = sender.fifo_size / kCreditUnitBytes;
    uint32_t min_free_units = ring_units;
    sender.slowest_receiver = 0;
    for (uint32_t receiver = 0; receiver < sender.num_receivers; ++receiver) {
        const uint32_t outstanding = receiver_pages_sent(sender, receiver) - receiver_pages_acked(sender, receiver);
        const uint32_t free_units = outstanding >= ring_units ? 0u : ring_units - outstanding;
        if (free_units < min_free_units) {
            min_free_units = free_units;
            sender.slowest_receiver = receiver;
        }
    }
    sender.last_min_free_units = min_free_units;
    asm volatile("fence r, w" ::: "memory");
    return min_free_units;
}

// Waits until every receiver has room for `bytes` at wr_ptr, wrap padding included. On expiry,
// slowest_receiver names a receiver that was short.
FORCE_INLINE WaitResult reserve_back_bounded(Sender& sender, uint32_t bytes, uint64_t budget_cycles) {
    const uint32_t units = sender_credit_units(sender, bytes);
    if (min_free(sender) >= units) {
        return WaitResult::Ready;
    }
    const cce_hart::WaitDeadline deadline(budget_cycles);
    while (min_free(sender) < units) {
        if (deadline.expired()) {
            return WaitResult::Expired;
        }
    }
    return WaitResult::Ready;
}

// Credits `units` to every receiver: absolute counts, behind every earlier data store.
FORCE_INLINE void publish_sent(const Sender& sender, uint32_t units) {
    asm volatile("fence w, w" ::: "memory");
    for (uint32_t receiver = 0; receiver < sender.num_receivers; ++receiver) {
        const uint32_t pages_sent = sender.pages_sent[kCreditStrideWords * receiver] + units;
        sender.pages_sent[kCreditStrideWords * receiver] = pages_sent;
        *cce_hart::peer_tl1_word(receiver_cce_index(sender, receiver), sender.remote_pages_sent_addr) = pages_sent;
    }
}

// Credits `bytes_per_receiver` the caller wrote at wr_ptr on every receiver, and advances wr_ptr.
FORCE_INLINE void finalize(Sender& sender, uint32_t bytes_per_receiver) {
    const uint32_t units = sender_credit_units(sender, bytes_per_receiver);
    publish_sent(sender, units);
    sender.fifo_wr_ptr =
        fifo_advance(sender.fifo_wr_ptr, bytes_per_receiver, sender.fifo_start_addr, sender.fifo_limit_page_aligned);
}

// Moves wr_ptr to the new page size's next boundary and credits the padding.
FORCE_INLINE void resize_sender(Sender& sender, uint32_t page_size) {
    const FifoResize resize = fifo_resize(sender.fifo_wr_ptr, page_size, sender.fifo_start_addr, sender.fifo_size);
    if (resize.padding_units != 0) {
        publish_sent(sender, resize.padding_units);
    }
    sender.fifo_wr_ptr = resize.fifo_ptr;
    sender.fifo_limit_page_aligned = resize.fifo_limit_page_aligned;
}

// Waits until every receiver has acked everything this sender credited.
FORCE_INLINE WaitResult barrier_bounded(const Sender& sender, uint64_t budget_cycles) {
    const cce_hart::WaitDeadline deadline(budget_cycles);
    for (uint32_t receiver = 0; receiver < sender.num_receivers; ++receiver) {
        while (sender.pages_acked[kCreditStrideWords * receiver] != sender.pages_sent[kCreditStrideWords * receiver]) {
            if (deadline.expired()) {
                return WaitResult::Expired;
            }
        }
    }
    return WaitResult::Ready;
}

// Writes wr_ptr back to the state block, so the next request to this pipe set resumes there.
FORCE_INLINE void store_sender_wr_ptr(const Sender& sender) {
    *state_block_word(sender.state_addr, offsetof(tt::tt_metal::CceSenderStateBlock, fifo_wr_ptr)) = sender.fifo_wr_ptr;
}

}  // namespace experimental::cce_prefetcher_pipe

#endif
