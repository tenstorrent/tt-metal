// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

inline void copy_collective_face(uint32_t from, uint32_t to) {
    const auto* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(from);
    auto* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(to);
#pragma GCC unroll 8
    for (uint32_t i = 0; i < 8; ++i) {
        dst[i] = src[i];
    }
}

// Each of two links gathers 42 adjacent output columns at its own L1 helper.
// Read both upper faces for B16 and all four faces for B32.
inline void collective_write(uint32_t core) {
    if (core >= 84) {
        return;
    }
    constexpr uint32_t face = 32 * BATCH_SIZE;
    constexpr uint32_t bytes = 2 * face;
    constexpr uint32_t payload = 42 * bytes;
    const uint32_t link = core / 42;
    const uint32_t xy = get_arg_val<uint32_t>(11 + link);
    const uint32_t slots = get_arg_val<uint32_t>(10) + (core % 42) * bytes;
    const uint32_t local = get_arg_val<uint32_t>(13);
    const auto helper = [xy](uint32_t p) { return get_noc_addr(xy & 255, xy >> 8, p); };
    cb_wait_front(6, 1);
    const uint32_t src = get_read_ptr(6);
#ifdef TP_SPLIT_RX
    // Distinct y coordinates hold the four rank slots on this link.
    constexpr uint32_t stride = 0;
    const uint32_t targets = get_arg_val<uint32_t>(12 - link);
#else
    constexpr uint32_t stride = payload;
#endif
    const uint32_t target = slots + local * stride;
    if constexpr (BATCH_SIZE >= 16) {
        noc_async_write(src, helper(target), bytes);
    } else {
        noc_async_write(src, helper(target), face);
        noc_async_write(src + 512, helper(target + face), face);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(helper(get_semaphore(6)), 1);
#ifdef STAGE_TIMES
#ifdef MOE
    constexpr uint32_t published = 10;
#else
    constexpr uint32_t published = 5;
#endif
    stamp(published);
#endif

    cb_reserve_back(34, 4);
    if constexpr (BATCH_SIZE == 1) {
        // The helper already has both active faces. Copy the local contribution
        // while its packet travels, retaining the producer tile until done.
        const uint32_t dst = get_write_ptr(34) + local * 2048;
        copy_collective_face(src, dst);
        copy_collective_face(src + 512, dst + 512);
    }
#if TP_READBACK
    // Keep this rank's contribution while its packet travels. Local
    // loopback DMA avoids asking each helper for 42 extra columns.
    const uint32_t dst = get_write_ptr(34) + local * 2048;
    if constexpr (BATCH_SIZE == 16) {
        noc_async_read(get_noc_addr(src), dst, bytes);
    } else {
        noc_async_read(get_noc_addr(src), dst, face);
        noc_async_read(get_noc_addr(src + 512), dst + 512, face);
    }
    noc_async_read_barrier();
#endif
    cb_pop_front(6, 1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7 + link)), 1);
#ifdef STAGE_TIMES
    stamp(published + 1);
#endif
    const uint32_t out = get_write_ptr(34);
    for (uint32_t rank = 0; rank < 4; ++rank) {
        const uint32_t offset = slots + rank * stride;
#if TP_READBACK
        if (rank == local) {
            continue;
        }
#endif
#ifdef TP_SPLIT_RX
        const uint32_t y = (targets >> (8 * rank)) & 255;
        static_assert((TP_READBACK >= 2 && BATCH_SIZE <= 8) || (TP_READBACK == 1 && BATCH_SIZE == 16));
        noc_async_read(get_noc_addr(xy & 255, y, offset), out + 2048 * rank, bytes);
#elif TP_READBACK > 1
        static_assert(BATCH_SIZE <= 8);
        noc_async_read(helper(offset), out + 2048 * rank, bytes);
#else
        if constexpr (BATCH_SIZE == 1) {
            // One NoC request per remote shard. The second packed face first
            // lands in inactive row 1, then moves to row 0 of the second face.
            if (rank != local) {
                noc_async_read(helper(offset), out + 2048 * rank, bytes);
            }
        } else if constexpr (BATCH_SIZE >= 16) {
            noc_async_read(helper(offset), out + 2048 * rank, bytes);
        } else {
            noc_async_read(helper(offset), out + 2048 * rank, face);
            noc_async_read(helper(offset + face), out + 2048 * rank + 512, face);
        }
#endif
    }
    noc_async_read_barrier();
#if TP_READBACK > 1
    // The packed remote pair fits in one inactive half of the tile.
    // Move its second face into the correct row before publishing.
    for (uint32_t rank = 0; rank < 4; ++rank) {
        if (rank != local) {
            const uint32_t base = out + 2048 * rank;
#if TP_READBACK == 2
            noc_async_read(get_noc_addr(base + face), base + 512, face);
#else
            for (uint32_t row = 0; row < BATCH_SIZE; ++row) {
                copy_collective_face(base + face + row * 32, base + 512 + row * 32);
            }
#endif
        }
    }
#if TP_READBACK == 2
    noc_async_read_barrier();
#endif
#endif
    if constexpr (BATCH_SIZE == 1) {
        for (uint32_t rank = 0; rank < 4; ++rank) {
            if (rank != local) {
                copy_collective_face(out + 2048 * rank + 32, out + 2048 * rank + 512);
            }
        }
    }
    cb_push_back(34, 4);
}
