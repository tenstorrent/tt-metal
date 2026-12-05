// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front data-movement helpers (the hcdense gr_read primitives, renamed): bounded polling, unicast / multicast of a
// page into a landing CB on other cores, flag-in-payload.
//
// Flag-in-payload: a landing page is the payload plus a 16 B tail; the sender stores 1 into the first word of the tail
// and writes payload + tail as ONE transaction, so the flag arrives in the same packet stream, after the data (in-order
// delivery from one source to one destination).  Receivers zero their tails at kernel start and poll them; the senders
// start several microseconds later (they have a DRAM read and a matmul in front of them).  Every wait is bounded: a
// protocol mistake ends the kernel with wrong data, never a hang (the callers go on and push / pop their CBs
// regardless). A landing CB sits at ONE L1 address on every core that declares it, so a sender uses the address of its
// own copy of the CB as the destination address on the receiver.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

constexpr uint32_t MF_FLAG_TAIL = 16;
// Status tensor pages (64 B each): worker dm kernel c -> c (0..63); token worker c -> MF_STATUS_TOKEN + c; reducer /
// gather core id -> MF_STATUS_RED + id.
constexpr uint32_t MF_STATUS_TOKEN = 128;
constexpr uint32_t MF_STATUS_RED = 256;
constexpr uint32_t MF_STATUS_PAGES = 288;

FORCE_INLINE volatile uint32_t* mf_flag_word(uint32_t page_base, uint32_t page_bytes) {
    return reinterpret_cast<volatile uint32_t*>(page_base + page_bytes - MF_FLAG_TAIL);
}

FORCE_INLINE void mf_clear_flags(uint32_t base, uint32_t page_bytes, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        *mf_flag_word(base + i * page_bytes, page_bytes) = 0;
    }
}

FORCE_INLINE void mf_set_flags(uint32_t base, uint32_t page_bytes, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        *mf_flag_word(base + i * page_bytes, page_bytes) = 1;
    }
}

// Result of one bounded wait: pages whose flag never arrived, polls spent (the whole call shares ONE budget).
struct MfWait {
    uint32_t timeouts;
    uint32_t spins;
};

// Spin until the tails of the `count` pages starting at `base` all hold 1.  `budget` = the TOTAL number of polls of the
// call (a lost flag costs the budget once, not once per page); pages still unflagged when it is spent are counted in
// `timeouts` and the caller goes on with whatever landed.  Blackhole's RISC L1 data cache is not coherent with NoC
// writes: every poll and the exit invalidate it (as the firmware's own semaphore waits do), so the payload that
// precedes a flag is read fresh as well.
FORCE_INLINE MfWait mf_wait_flags(uint32_t base, uint32_t page_bytes, uint32_t count, uint32_t budget) {
    MfWait w{0, 0};
    invalidate_l1_cache();
    for (uint32_t i = 0; i < count; ++i) {
        volatile uint32_t* flag = mf_flag_word(base + i * page_bytes, page_bytes);
        while (*flag != 1) {
            invalidate_l1_cache();
            if (w.spins >= budget) {
                ++w.timeouts;
                break;
            }
            ++w.spins;
        }
    }
    invalidate_l1_cache();
    return w;
}

// One 64 B status record per (kernel kind, core) into page `page` of the status tensor (uint32 rows of 16): [magic,
// timeouts, spins, extra, 0 ...].  The host reads it after every launch: a wait that ran out of budget leaves its trace
// here.  `scratch` is a CB region of >= 128 B (aligned up to 64 B here).  The caller's final write barrier covers the
// write.
template <typename Accessor>
FORCE_INLINE void mf_write_status(
    const Noc& noc, const Accessor& status, uint32_t page, uint32_t scratch, MfWait w, uint32_t extra) {
    const uint32_t a = (scratch + 63u) & ~63u;
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(a);
    p[0] = 0x57A70001u;
    p[1] = w.timeouts;
    p[2] = w.spins;
    p[3] = extra;
    for (uint32_t i = 4; i < 16; ++i) {
        p[i] = 0;
    }
    noc.async_write(CoreLocalMem<uint32_t>(a), status, 64, {}, {.page_id = page});
}

FORCE_INLINE void mf_send(
    const Noc& noc, uint32_t src_addr, uint32_t bytes, uint32_t noc_x, uint32_t noc_y, uint32_t dst_addr) {
    noc.async_write(
        CoreLocalMem<uint32_t>(src_addr),
        UnicastEndpoint{},
        bytes,
        {},
        {.noc_x = noc_x, .noc_y = noc_y, .addr = dst_addr});
}

// Multicast `bytes` from `src_addr` into landing CB `dst` at `offset_bytes` on every core of the NoC-0 rectangle.
FORCE_INLINE void mf_mcast(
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
    constexpr bool from_far_corner = noc_index != 0;  // NOC_1 starts at the bottom-right corner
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

// Copy the bf16 tile row `r` (two runs of 16 values, face layout) into 16 words at `dst`:  element (r, c) is the 16-bit
// word (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15) of the tile.
FORCE_INLINE void mf_tile_row_to_words(const volatile uint32_t* tile, uint32_t r, volatile uint32_t* dst) {
    const volatile uint32_t* lo = tile + (r >> 4) * 256 + (r & 15) * 8;  // u32 words: 512 u16 per face row-block
    const volatile uint32_t* hi = lo + 128;
    for (uint32_t i = 0; i < 8; ++i) {
        dst[i] = lo[i];
        dst[8 + i] = hi[i];
    }
}
