// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// PrefetcherPipe receiver helpers for CCEs, whose sender is another CCE, and the FIFO arithmetic the
// CCE sender (internal/cce_prefetcher_pipe_sender.h) shares with them.
//
// A CCE has no NoC, so these replace prefetcher_pipe.h's NoC paths with loads and stores: the
// sender writes FIFO data and credits into each receiver's TL1 through cce_sram_address, the receiver
// stores its acks into the sender's TL1 the same way, and each side reads words another agent wrote
// through its own uncached alias. Data stores, then `fence w, w`, then an absolute credit store; FIFO
// reads, then `fence r, w`, then an absolute ack store. The layout is cce_prefetcher_pipe_layout.hpp;
// counts are kCceReceiverCreditUnitBytes units, and the FIFO geometry (page-aligned limit, wrap padding,
// resize padding) is the Blackhole remote CB's.
//
// Bounded waits take a budget in rdcycle cycles, where 0 never expires, and return WaitResult. They
// leave the interface unchanged when they expire.

#pragma once

#include <stdint.h>

#include "internal/risc_attribs.h"

#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DRISC)

#include "dev_mem_map.h"
#include "experimental/cce_hart.h"
#include "internal/circular_buffer_interface.h"
#include "hostdev/cce_prefetcher_pipe_layout.hpp"

namespace experimental::cce_prefetcher_pipe {

static_assert(REMOTE_CIRCULAR_BUFFER_ALIGNED_PAGE_SIZE == tt::tt_metal::kCceReceiverCreditUnitBytes);

inline constexpr uint32_t kCreditUnitBytes = tt::tt_metal::kCceReceiverCreditUnitBytes;

enum class WaitResult : uint32_t { Ready = 0, Expired = 1, Stopped = 2 };

// Credit units a transfer of `bytes` at `fifo_ptr` covers: it also covers the gap past the page-aligned
// limit when it reaches that limit.
FORCE_INLINE uint32_t fifo_credit_units(
    uint32_t fifo_ptr, uint32_t bytes, uint32_t fifo_start_addr, uint32_t fifo_size, uint32_t fifo_limit_page_aligned) {
    if (fifo_ptr + bytes >= fifo_limit_page_aligned) {
        bytes += fifo_start_addr + fifo_size - fifo_limit_page_aligned;
    }
    return bytes / kCreditUnitBytes;
}

// The FIFO pointer after a transfer of `bytes` at `fifo_ptr`.
FORCE_INLINE uint32_t
fifo_advance(uint32_t fifo_ptr, uint32_t bytes, uint32_t fifo_start_addr, uint32_t fifo_limit_page_aligned) {
    const uint32_t next_fifo_ptr = fifo_ptr + bytes;
    return next_fifo_ptr >= fifo_limit_page_aligned ? fifo_start_addr + (next_fifo_ptr - fifo_limit_page_aligned)
                                                    : next_fifo_ptr;
}

// The padding, in credit units, that moves `fifo_ptr` to the first `page_size` boundary of the resized
// FIFO, and that boundary.
struct FifoResize {
    uint32_t fifo_ptr;
    uint32_t fifo_limit_page_aligned;
    uint32_t padding_units;
};

FORCE_INLINE FifoResize
fifo_resize(uint32_t fifo_ptr, uint32_t page_size, uint32_t fifo_start_addr, uint32_t fifo_size) {
    FifoResize resize;
    resize.fifo_limit_page_aligned = fifo_start_addr + fifo_size - fifo_size % page_size;
    const uint32_t offset = fifo_ptr - fifo_start_addr;
    const uint32_t next_fifo_ptr = fifo_start_addr + ((offset + page_size - 1) / page_size) * page_size;
    if (next_fifo_ptr >= resize.fifo_limit_page_aligned) {
        resize.fifo_ptr = fifo_start_addr;
        resize.padding_units = (fifo_start_addr + fifo_size - fifo_ptr) / kCreditUnitBytes;
    } else {
        resize.fifo_ptr = next_fifo_ptr;
        resize.padding_units = (next_fifo_ptr - fifo_ptr) / kCreditUnitBytes;
    }
    return resize;
}

struct Receiver {
    uint32_t config_addr;
    uint32_t fifo_start_addr;
    uint32_t fifo_size;
    uint32_t fifo_limit_page_aligned;
    uint32_t fifo_page_size;
    uint32_t fifo_rd_ptr;
    uint32_t pages_acked;
    volatile uint32_t* pages_sent;
    volatile uint32_t* local_pages_acked;
    volatile uint32_t* remote_pages_acked;
};

// Loads the config page at `config_addr` and this receiver's rd_ptr and acked count. Call
// resize_receiver_bounded before the first wait.
FORCE_INLINE Receiver receiver_init(uint32_t config_addr) {
    volatile uint32_t* config_page = cce_hart::own_tl1_words(config_addr);
    Receiver receiver;
    receiver.config_addr = config_addr;
    receiver.fifo_start_addr = config_page[tt::tt_metal::kCceReceiverFifoStartAddrOffset / sizeof(uint32_t)];
    receiver.fifo_size = config_page[tt::tt_metal::kCceReceiverFifoSizeOffset / sizeof(uint32_t)];
    receiver.fifo_limit_page_aligned = receiver.fifo_start_addr + receiver.fifo_size;
    receiver.fifo_page_size = kCreditUnitBytes;
    receiver.fifo_rd_ptr = config_page[tt::tt_metal::kCceReceiverFifoRdPtrOffset / sizeof(uint32_t)];
    receiver.pages_acked = config_page[tt::tt_metal::kCceReceiverPagesAckedOffset / sizeof(uint32_t)];
    receiver.pages_sent = cce_hart::own_tl1_words(config_addr + tt::tt_metal::kCceReceiverCreditLineOffset);
    receiver.local_pages_acked = cce_hart::own_tl1_words(config_addr + tt::tt_metal::kCceReceiverPagesAckedOffset);
    receiver.remote_pages_acked = cce_hart::peer_tl1_word(
        config_page[tt::tt_metal::kCceReceiverSenderIndexOffset / sizeof(uint32_t)],
        config_page[tt::tt_metal::kCceReceiverRemotePagesAckedAddrOffset / sizeof(uint32_t)]);
    return receiver;
}

FORCE_INLINE uint32_t receiver_credit_units(const Receiver& receiver, uint32_t num_pages) {
    return fifo_credit_units(
        receiver.fifo_rd_ptr,
        num_pages * receiver.fifo_page_size,
        receiver.fifo_start_addr,
        receiver.fifo_size,
        receiver.fifo_limit_page_aligned);
}

FORCE_INLINE uint32_t received_units(const Receiver& receiver) { return *receiver.pages_sent - receiver.pages_acked; }

// Whether `num_pages` pages are at the front, without waiting.
FORCE_INLINE bool front_ready(const Receiver& receiver, uint32_t num_pages) {
    return received_units(receiver) >= receiver_credit_units(receiver, num_pages);
}

// The page at the front, read through the uncached alias.
FORCE_INLINE const volatile uint32_t* front_words(const Receiver& receiver) {
    return cce_hart::own_tl1_words(receiver.fifo_rd_ptr);
}

FORCE_INLINE void publish_acked(Receiver& receiver, uint32_t units) {
    receiver.pages_acked += units;
    *receiver.local_pages_acked = receiver.pages_acked;
    asm volatile("fence r, w" ::: "memory");
    *receiver.remote_pages_acked = receiver.pages_acked;
}

FORCE_INLINE void pop_front(Receiver& receiver, uint32_t num_pages) {
    const uint32_t bytes = num_pages * receiver.fifo_page_size;
    const uint32_t units = receiver_credit_units(receiver, num_pages);
    receiver.fifo_rd_ptr =
        fifo_advance(receiver.fifo_rd_ptr, bytes, receiver.fifo_start_addr, receiver.fifo_limit_page_aligned);
    publish_acked(receiver, units);
}

// Moves rd_ptr to the new page size's next boundary. The padding is acked only once the sender has
// credited it, so acked never passes sent; that wait is the bounded part, and it also ends with Stopped
// once `stop_requested()` holds. Either way the interface is unchanged.
template <typename StopRequested>
FORCE_INLINE WaitResult
resize_receiver_bounded(Receiver& receiver, uint32_t page_size, uint64_t budget_cycles, StopRequested stop_requested) {
    const FifoResize resize =
        fifo_resize(receiver.fifo_rd_ptr, page_size, receiver.fifo_start_addr, receiver.fifo_size);
    if (resize.padding_units != 0) {
        const cce_hart::WaitDeadline deadline(budget_cycles);
        while (received_units(receiver) < resize.padding_units) {
            if (stop_requested()) {
                return WaitResult::Stopped;
            }
            if (deadline.expired()) {
                return WaitResult::Expired;
            }
        }
        publish_acked(receiver, resize.padding_units);
    }
    receiver.fifo_rd_ptr = resize.fifo_ptr;
    receiver.fifo_limit_page_aligned = resize.fifo_limit_page_aligned;
    receiver.fifo_page_size = page_size;
    return WaitResult::Ready;
}

// Writes rd_ptr back to the config page, so the next kernel on this pipe set resumes there.
FORCE_INLINE void store_receiver_rd_ptr(const Receiver& receiver) {
    *cce_hart::own_tl1_words(receiver.config_addr + tt::tt_metal::kCceReceiverFifoRdPtrOffset) = receiver.fifo_rd_ptr;
}

}  // namespace experimental::cce_prefetcher_pipe

#endif
