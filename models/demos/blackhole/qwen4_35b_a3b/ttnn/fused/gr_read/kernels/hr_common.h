// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Shared data-movement helpers of the single-program Qwen4 gr_read (TP=1): bounded semaphore wait, unicast tile send
// into a landing CB on another core, multicast of a tile into a NoC rectangle plus the semaphore raise on every
// destination. A landing CB sits at one L1 address on every core that declares it, so a sender uses its own CB's
// address as the destination address on the receiver.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

// Spin until the semaphore equals `value`; gives up (returns false, the kernel goes on with whatever landed) after a
// bound so that a protocol mistake cannot hang the device.
FORCE_INLINE bool hr_wait(Semaphore<>& sem, uint32_t value) {
    for (uint32_t i = 0; i < 60000000u; ++i) {
        if (sem.value() == value) {
            return true;
        }
    }
    return false;
}

FORCE_INLINE void hr_send(
    const Noc& noc, uint32_t src_addr, uint32_t bytes, uint32_t noc_x, uint32_t noc_y, uint32_t dst_addr) {
    noc.async_write(
        CoreLocalMem<uint32_t>(src_addr),
        UnicastEndpoint{},
        bytes,
        {},
        {.noc_x = noc_x, .noc_y = noc_y, .addr = dst_addr});
}

// Multicast `bytes` from `src_addr` into landing CB `dst` at `offset_bytes` on every core of the NoC-0 rectangle.
FORCE_INLINE void hr_mcast(
    const Noc& noc,
    uint32_t src_addr,
    const DataflowBuffer& dst,
    uint32_t bytes,
    uint32_t offset_bytes,
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1) {
    const uint32_t num_dests = (x1 - x0 + 1) * (y1 - y0 + 1);
    constexpr bool from_far_corner = noc_index != 0;  // NOC_1: start at the bottom-right corner
    noc.async_write_multicast(
        CoreLocalMem<uint32_t>(src_addr),
        dst,
        bytes,
        num_dests,
        {},
        {.noc_x_start = from_far_corner ? x1 : x0,
         .noc_y_start = from_far_corner ? y1 : y0,
         .noc_x_end = from_far_corner ? x0 : x1,
         .noc_y_end = from_far_corner ? y0 : y1,
         .offset_bytes = offset_bytes});
}

FORCE_INLINE void hr_raise_rect(Semaphore<>& sem, const Noc& noc, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    for (uint32_t x = x0; x <= x1; ++x) {
        for (uint32_t y = y0; y <= y1; ++y) {
            sem.up(noc, x, y, 1);
        }
    }
}

// Raise `sem` by one on every core of the NoC-0 rectangle: `multicast` = one multicast atomic increment, otherwise one
// unicast increment per core.  The sender must not be inside the rectangle.
template <bool multicast>
FORCE_INLINE void hr_inc_rect(Semaphore<>& sem, const Noc& noc, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
    if constexpr (multicast) {
        const uint32_t num_dests = (x1 - x0 + 1) * (y1 - y0 + 1);
        constexpr bool from_far_corner = noc_index != 0;
        sem.inc_multicast(
            noc,
            from_far_corner ? x1 : x0,
            from_far_corner ? y1 : y0,
            from_far_corner ? x0 : x1,
            from_far_corner ? y0 : y1,
            1,
            num_dests);
    } else {
        hr_raise_rect(sem, noc, x0, y0, x1, y1);
    }
}

// Flag-in-payload protocol of the multicasts (r tiles: 4 senders, lr tiles: 8 senders).  A landing CB page is the tile
// plus a 16 B tail; the sender stores 1 into the first word of the tail and multicasts the whole page, so the flag
// lands in the same packet as the data and, being the last word, after it.  Receivers zero the tails at kernel start
// (the senders start 3 us or more later) and poll them; no semaphore, acknowledgement or second multicast is needed.
constexpr uint32_t HR_FLAG_TAIL = 16;

FORCE_INLINE volatile uint32_t* hr_flag_word(uint32_t page_base, uint32_t page_bytes) {
    return reinterpret_cast<volatile uint32_t*>(page_base + page_bytes - HR_FLAG_TAIL);
}

FORCE_INLINE void hr_clear_flags(uint32_t base, uint32_t page_bytes, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        *hr_flag_word(base + i * page_bytes, page_bytes) = 0;
    }
}

// Spin until the tails of the `count` pages starting at `base` all hold 1 (bounded like hr_wait).
FORCE_INLINE bool hr_wait_flags(uint32_t base, uint32_t page_bytes, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        volatile uint32_t* flag = hr_flag_word(base + i * page_bytes, page_bytes);
        uint32_t spins = 0;
        while (*flag != 1) {
            if (++spins > 60000000u) {
                return false;
            }
        }
    }
    return true;
}
