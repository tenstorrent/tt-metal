// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_attention {
#if GQA_GATHER & 1
inline void collect_both(uint32_t core) {
    // The normalized tile pair is immutable through the kernel.
    // Only the forty projection workers need either operand.
    if (core < 84) {
        cb_wait_front(50, 1);
        cb_wait_front(61, 1);
    }
    barrier(core);
    if (core < WIDTH) {
        cb_reserve_back(2, 84);
        cb_reserve_back(60, 84);
        const uint32_t hi = get_read_ptr(50), lo = get_read_ptr(61);
        const uint32_t dst = get_write_ptr(2), dst_lo = get_write_ptr(60);
        for (uint32_t i = 0; i < 84; ++i) {
            const uint32_t peer = (i + core * 2) % 84;
            pull(peer, hi, dst + peer * 2048);
            pull(peer, lo, dst_lo + peer * 2048);
        }
        // Also retires the optional NoC1 input-weight tail on these cores.
        noc_async_read_barrier();
        cb_push_back(2, 84);
        cb_push_back(60, 84);
    }
    if (core < 84) {
        cb_pop_front(50, 1);
        cb_pop_front(61, 1);
    }
}
#endif

#if GQA_GATHER & 2
inline void collect_direct(uint32_t core) {
    // The reader assigns one sequence per SDPA worker after issuing
    // the input weight column. All rows of other users can stay at
    // the projection core. Pull each Q plane straight into head order.
    cb_wait_front(12, 1);
    auto* info = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(12));
    const uint32_t row = adaptive ? info[2] : core / group;
    const uint32_t assignment = adaptive ? info[3] : 0;
    const uint32_t lane = adaptive ? assignment & 255u : core % group;
    const uint32_t slots = adaptive ? assignment >> 8 : group;
    const uint32_t pages = pages_for(info[0]);
    const bool live = lane < workers(pages, slots);
    cb_reserve_back(4, cascade_query::stride);
    if (live) {
        cb_reserve_back(11, cascade_query::tiles);
        clear_tiles(get_write_ptr(11), cascade_query::tiles);
        noc_async_read_barrier();
    }
    const uint32_t count = core < cascade_query::low_columns ? 2 : 1;
    if (core < WIDTH) {
        cb_wait_front(6, count);
    }
    barrier(core);
    if (live) {
        const uint32_t offset = half_row(row, 0);
        const uint32_t src = get_read_ptr(6) + offset;
        const uint32_t q = get_write_ptr(11);
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t peer = (core + i) % 32;
            const uint32_t dst = q + (peer % 4) * 2048 + half_row(peer / 4, 0);
            noc_async_read_one_packet_set_state(peer_addr(peer, src), 32);
            noc_async_read_one_packet_with_state(src, dst);
            noc_async_read_one_packet_with_state(src + 512, dst + 512);
            noc_async_read_one_packet_with_state(src + 2048, dst + 8192);
            noc_async_read_one_packet_with_state(src + 2560, dst + 8704);
        }
        // This same leaf owns both the local current-row bypass
        // and the DRAM append, with either one or two K planes.
        if (lane == ((pages - 1) % 96) / span(pages, slots)) {
            const uint32_t packed = get_write_ptr(4) + offset;
            for (uint32_t peer = 32; peer < 40; ++peer) {
                const uint32_t dst = packed + peer * 2048;
                noc_async_read_one_packet_set_state(peer_addr(peer, src), 32);
                noc_async_read_one_packet_with_state(src, dst);
                noc_async_read_one_packet_with_state(src + 512, dst + 512);
#ifdef SPLIT_KEY
                if (peer < cascade_query::low_columns && (peer < 36 || cascade_query::value_tiles == 32)) {
                    noc_async_read_one_packet_with_state(src + 2048, dst + 40 * 2048);
                    noc_async_read_one_packet_with_state(src + 2560, dst + 40 * 2048 + 512);
                }
#endif
            }
        }
        noc_async_read_barrier();
    }
    // CB6 carries at most two immutable source slots until the mixer
    // barrier. The output projection uses a later slot or TP's CB62.
    if (core < WIDTH) {
        cb_pop_front(6, count);
    }
    cb_push_back(4, cascade_query::stride);
}
#endif
}  // namespace cascade_attention
