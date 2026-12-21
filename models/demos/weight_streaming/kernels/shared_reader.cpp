// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared expert, cluster core data movement (NCRISC, NOC1: in-cluster traffic and the posted row writes to the end
// cores; no DRAM reads, so nothing from outside the cluster's rectangle lands on its multicast NoC). Host side:
// fold.shared_parts(). Cluster core J of cluster CL computes the cluster's row tiles i = 0, 1, .. (global row tile
// CL + NCL i); shared_compute.cpp does the math, this kernel feeds it and ships its results. A non-blocking loop over
// four queues:
// - x blocks (push_x_blocks): the hub multicasts each row tile's NB = KT / BK blocks into this core's x ring (NX
//   slots of BK tiles, CB 0) and then the slot's flag (block s into slot s % NX, flag value s + 1). Block s is pushed
//   to compute once its flag reads s + 1. When compute has popped block c, c + 1 goes into this core's word J of the
//   XPROG of the feeder of block c + NX (the feeder of row tile i is i % NF; NF = 1: the hub), which reuses the slot
//   once every cluster core has popped block c.
// - h tiles (send_h_tiles): compute's NPAIR h tiles of row tile i (CB 16) go into the hub's h ring slot i % NS at this
//   core's tiles (J NPAIR ..), then, once acknowledged, + 1 on that slot's arrival count at the hub. No slot credits
//   are needed: a core's h tiles of row i need all its x blocks of row i, and the hub multicasts the last of them
//   only once every cluster core has popped block NB (i + 1) - NX; with NX <= 2 NB - 1 that block is in row i - 1, so
//   every core is in the gate/up of row i - 1 or later and has finished the down of row i - 3 (NS = 3): the hub's
//   multicast out of slot i % NS (row i - 3) has left.
// - h rows (push_h_rows): the hub multicasts each whole h row (KTD tiles) into slot q % NS of this core's h ring
//   (CB 2) and then the slot's flag (q + 1); row q is pushed to compute once its flag reads q + 1.
// - y rows (send_y_rows): each row tile of CB 17 (32 rows x DC * 32 columns, row-major, compute's pack-untilize) goes
//   to the end core that owns it, half a row tile (16 rows) at a time, into that end core's L1 ring. The cluster's
//   row tile i belongs to end core e = i % NE, as its k = i / NE-th; its half h (rows 16 h .. 16 h + 15) is the end
//   core's half m = 2 k + h and goes into ring slot h (16 rows of RB bytes, this core's columns at byte C0 * 64),
//   tokens < T only; then m + 1 into the slot's flag word for this core (h GC + J), both posted through the same
//   command buffer (the flag lands after the rows). Slot h is free for half m once end core e's credit word in this
//   core's FCRED reads m - 1 (the end core has copied out half m - 2).
// Start: this core's state words are zeroed (x flags, h flags, FCRED: their L1 is another program's between
// launches), then + 1 on the start barrier master's semaphore 2 (end core 0 of cluster 0); then a wait for semaphore
// 3, which the master sets once every member has cleared its words.
// CT: 0 NPAIR (gate/up pairs a core), 1 BK (x block tiles), 2 KTD (h row tiles), 3 DC (down columns a core), 4 NS (h
//     ring slots), 5 NX (x ring slots), 6 x flags, 7 XPROG, 8 h ring, 9 h flags, 10 h arrival counts (L1 addresses,
//     the same on every core), 11 h tile bytes, 12, 13 (unused), 14 RB (y row bytes: H * 2), 15 NCL (clusters),
//     16 KT (x row tiles), then TensorAccessorArgs (unused), then NE (end cores a cluster), the end ring, the end
//     flags (end core L1), FCRED, the flag scratch word (this core's L1), GC (cores a cluster).
// RT: 0 J, 1 the cluster's row tiles, 2 the cluster's x blocks, 3 C0 (this core's first down column), 4 CL, 5 (unused),
//     6 T (tokens), 7 NF (x feeders), 8 + f: feeder f's NoC x | y << 8 (feeder 0: the hub), then the cluster's NE end
//     cores' NoC x | y << 8, then the start barrier master's.
// State words (flags, credits, counts) are 16 B apart.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t NPAIR = get_compile_time_arg_val(0);
    constexpr uint32_t BK = get_compile_time_arg_val(1);
    constexpr uint32_t KTD = get_compile_time_arg_val(2);
    constexpr uint32_t DC = get_compile_time_arg_val(3);
    constexpr uint32_t NS = get_compile_time_arg_val(4);
    constexpr uint32_t NX = get_compile_time_arg_val(5);
    constexpr uint32_t x_flags = get_compile_time_arg_val(6);
    constexpr uint32_t x_progress = get_compile_time_arg_val(7);
    constexpr uint32_t h_ring = get_compile_time_arg_val(8);
    constexpr uint32_t h_flags = get_compile_time_arg_val(9);
    constexpr uint32_t h_arrivals = get_compile_time_arg_val(10);
    constexpr uint32_t h_tile_bytes = get_compile_time_arg_val(11);
    constexpr uint32_t RB = get_compile_time_arg_val(14);
    constexpr uint32_t NCL = get_compile_time_arg_val(15);
    constexpr uint32_t KT = get_compile_time_arg_val(16);
    constexpr auto unused_args = TensorAccessorArgs<17>();
    constexpr uint32_t end_args = unused_args.next_compile_time_args_offset();
    constexpr uint32_t NE = get_compile_time_arg_val(end_args);
    constexpr uint32_t end_ring = get_compile_time_arg_val(end_args + 1);
    constexpr uint32_t end_flags = get_compile_time_arg_val(end_args + 2);
    constexpr uint32_t end_credits = get_compile_time_arg_val(end_args + 3);
    constexpr uint32_t flag_scratch = get_compile_time_arg_val(end_args + 4);
    constexpr uint32_t GC = get_compile_time_arg_val(end_args + 5);
    constexpr uint32_t x_ring_cb = tt::CBIndex::c_0, h_ring_cb = tt::CBIndex::c_2;
    constexpr uint32_t h_cb = tt::CBIndex::c_16, y_cb = tt::CBIndex::c_17;
    constexpr uint32_t y_row_bytes = DC * 64;  // a y row's bytes at this core's columns
    constexpr uint32_t H_TRID = 0xE;           // the h tile writes' transaction id

    const uint32_t J = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1), x_blocks = get_arg_val<uint32_t>(2);
    const uint32_t C0 = get_arg_val<uint32_t>(3), CL = get_arg_val<uint32_t>(4), T = get_arg_val<uint32_t>(6);
    const uint32_t NF = get_arg_val<uint32_t>(7);
    const uint32_t hub = get_arg_val<uint32_t>(8), hub_x = hub & 0xFF, hub_y = hub >> 8;
    auto state_word = [](uint32_t base, uint32_t i) {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16);
    };

    {  // the start: state words zeroed, then the barrier
        for (uint32_t i = 0; i < NX; ++i) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x_flags + i * 16) = 0;
        }
        for (uint32_t i = 0; i < NS; ++i) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h_flags + i * 16) = 0;
        }
        for (uint32_t e = 0; e < NE; ++e) {
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(end_credits + e * 16) = 0;
        }
        const uint32_t master_xy = get_arg_val<uint32_t>(8 + NF + NE);
        noc_semaphore_inc(get_noc_addr(master_xy & 0xFF, master_xy >> 8, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
    }
    // ---- x blocks: push landed blocks to compute, credit popped ones to the feeder that reuses their slot
    uint32_t x_pushed = 0, x_credited = 0, x_popped = 0;
    const uintptr_t x_acked_reg = (uintptr_t)get_cb_tiles_acked_ptr(x_ring_cb);
    uint16_t x_acked_last = (uint16_t)reg_read(x_acked_reg);
    constexpr uint32_t NB = KT / BK;
    auto push_x_blocks = [&]() -> bool {
        bool moved = false;
        if (x_pushed < x_blocks && cb_pages_reservable_at_back(x_ring_cb, BK)) {
            invalidate_l1_cache();
            if (state_word(x_flags, x_pushed % NX) >= x_pushed + 1) {
                cb_reserve_back(x_ring_cb, BK);
                cb_push_back(x_ring_cb, BK);
                ++x_pushed;
                moved = true;
            }
        }
        const uint16_t acked = (uint16_t)reg_read(x_acked_reg);
        x_popped += (uint16_t)(acked - x_acked_last);
        x_acked_last = acked;
        while (x_credited < x_popped / BK) {
            const uint32_t reuser = x_credited + NX;  // the block that reuses the popped block's slot
            if (reuser < x_blocks) {
                const uint32_t feeder_xy = get_arg_val<uint32_t>(8 + (reuser / NB) % NF);
                noc_inline_dw_write(
                    get_noc_addr(feeder_xy & 0xFF, feeder_xy >> 8, x_progress + J * 16), x_credited + 1);
            }
            ++x_credited;
            moved = true;
        }
        return moved;
    };

    // ---- h tiles: this core's h tiles of each row into the hub's h ring, then + 1 on the slot's arrival count
    uint32_t h_sent = 0;
    bool h_in_flight = false;
    auto send_h_tiles = [&]() -> bool {
        if (h_in_flight) {
            if (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, H_TRID)) {
                return false;
            }
            noc_semaphore_inc(get_noc_addr(hub_x, hub_y, h_arrivals + (h_sent % NS) * 16), 1);
            cb_pop_front(h_cb, NPAIR);
            ++h_sent;
            h_in_flight = false;
            return true;
        }
        if (h_sent >= rows || !cb_pages_available_at_front(h_cb, NPAIR)) {
            return false;
        }
        noc_async_write_one_packet_with_trid(
            get_read_ptr(h_cb),
            get_noc_addr(hub_x, hub_y, h_ring + ((h_sent % NS) * KTD + J * NPAIR) * h_tile_bytes),
            NPAIR * h_tile_bytes,
            H_TRID);
        noc_async_write_set_trid(0);
        h_in_flight = true;
        return true;
    };

    // ---- h rows: push each whole h row the hub multicast to compute once its flag is in
    uint32_t h_rows_pushed = 0;
    auto push_h_rows = [&]() -> bool {
        if (h_rows_pushed >= rows || !cb_pages_reservable_at_back(h_ring_cb, KTD)) {
            return false;
        }
        invalidate_l1_cache();
        if (state_word(h_flags, h_rows_pushed % NS) < h_rows_pushed + 1) {
            return false;
        }
        cb_reserve_back(h_ring_cb, KTD);
        cb_push_back(h_ring_cb, KTD);
        ++h_rows_pushed;
        return true;
    };

    // ---- y rows: each row tile's rows at this core's columns into the owning end core's ring, a half at a time
    uint32_t y_sent = 0;
    bool y_in_flight = false;
    uint32_t y_half = 0;  // (the half of row tile y_sent to send next)
    auto send_y_rows = [&]() -> bool {
        if (y_in_flight) {
            if (!ncrisc_noc_posted_writes_sent(noc_index)) {
                return false;
            }
            y_in_flight = false;
            if (++y_half < 2) {
                return true;
            }
            y_half = 0;
            cb_pop_front(y_cb, DC);
            ++y_sent;
            return true;
        }
        if (y_sent >= rows || !cb_pages_available_at_front(y_cb, DC)) {
            return false;
        }
        const uint32_t row_tile = CL + NCL * y_sent;
        uint32_t src = get_read_ptr(y_cb);
#ifdef EP_SHARED
        constexpr uint32_t S = get_compile_time_arg_val(12);
        constexpr uint32_t shared = get_compile_time_arg_val(13);
        const auto partial = TensorAccessor(unused_args, get_arg_val<uint32_t>(5), RB);
        for (uint32_t i = 0; i < 32 && row_tile * 32 + i < T; ++i) {
            noc_async_write(
                src + i * y_row_bytes, partial.get_noc_addr((row_tile * 32 + i) * S + shared, C0 * 64), y_row_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(y_cb, DC);
        ++y_sent;
#else
        const uint32_t end = y_sent % NE, half = 2 * (y_sent / NE) + y_half;
        invalidate_l1_cache();
        if (half >= 2 && state_word(end_credits, end) < half - 1) {
            return false;
        }
        const uint32_t end_xy = get_arg_val<uint32_t>(8 + NF + end), end_x = end_xy & 0xFF, end_y = end_xy >> 8;
        const uint32_t slot = end_ring + y_half * 16 * RB + C0 * 64;
        src += y_half * 16 * y_row_bytes;
        for (uint32_t i = 0; i < 16 && row_tile * 32 + 16 * y_half + i < T; ++i, src += y_row_bytes) {
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                src, get_noc_addr(end_x, end_y, slot + i * RB), y_row_bytes);
        }
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_scratch) = half + 1;
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
            flag_scratch, get_noc_addr(end_x, end_y, end_flags + (y_half * GC + J) * 16), 4);
        y_in_flight = true;
#endif
        return true;
    };

    while (true) {
        const bool x_moved = push_x_blocks();
        const bool h_tiles_moved = send_h_tiles();
        const bool h_rows_moved = push_h_rows();
        const bool y_moved = send_y_rows();
        if (!x_moved && !h_tiles_moved && !h_rows_moved && !y_moved && x_pushed >= x_blocks && h_sent >= rows &&
            h_rows_pushed >= rows && y_sent >= rows) {
            break;
        }
    }
    noc_async_write_barrier();
    noc_async_posted_writes_flushed();
}
