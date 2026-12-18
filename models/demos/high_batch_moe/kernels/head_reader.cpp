// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The head's BRISC (head.py; NOC0: the DRAM reads, and the tilized x pieces up the column into the hub). Core c of a
// router group of GS cores:
//   - the router weights: W_r^T's expert tiles [EPC c, EPC (c + 1)), all KT K tiles each, into CB 0 (K-major: expert
//     tile e's K tile k at k EPC + e), pushed a piece of BK K tiles at a time between the x pieces (the first row
//     tile's router starts on the first piece), and those experts' id tiles (CB 6) before them;
//   - x: a row tile's K tiles come in NP = KT / BK pieces; piece p of every row tile of the group is core p % GS's. For
//     each of mine, in stream order (s = NP i + p): its 32 row pieces of BK 64 B (DRAM) into CB 3 for the compute's
//     tilize; then the tilized piece (CB 2) into the hub's relay slot s % NR once the slot is free (s < NR, or my
//     relay grant word, written by the hub, reads s + 1), then s + 1 into the slot's flag word at the hub. Both writes
//     are posted (the only acks on this NoC are the DRAM reads') and go through the same command buffer, on one NoC
//     and virtual channel: the flag lands after its payload. The hub (the group's NOC1 multicast start end)
//     multicasts the piece into every group core's x ring. NOC0 runs toward the hub's end of the column: no wrap.
//     The first relay write waits for the NCRISC's start barrier (semaphore 6): every core's relay flags cleared.
// A pass of the loop: the next W_r^T piece (the first at once, the rest once my first x read is done), an x read if
// CB 3 has room, a relay write if a tilized piece is ready and its slot granted.
// Arguments: kernel_args.HEAD_READER_CT / HEAD_READER_RT.
//   RT_X, RT_WRT, RT_IDS: x, W_r^T, id tiles (DRAM addresses), RT_FIRST_ROW_TILE: the group's first row tile,
//     RT_ROW_TILES: its row tiles, RT_C: c,
//     RT_STAMPS: stamps (0: start, 5: weights in; wall-clock cycles: 6 waiting for x reads, 7 waiting for relay slots),
//     RT_HUB: the hub's NoC x | y << 8.
//   CT_KT, CT_BK, CT_EPC, CT_GS, CT_X_ROW_BYTES: x row bytes, CT_NR: relay slots, CT_RELAY_RING: relay ring,
//     CT_RELAY_FLAGS: relay flags, CT_RELAY_GRANT: relay grant word, CT_FLAG_SRC: a scratch word (the relay flag's
//     source), then CT_ACCESSORS: TensorAccessorArgs of x, W_r^T, the id tiles.
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(CT_KT);
    constexpr uint32_t BK = get_compile_time_arg_val(CT_BK);
    constexpr uint32_t EPC = get_compile_time_arg_val(CT_EPC);
    constexpr uint32_t GS = get_compile_time_arg_val(CT_GS);
    constexpr uint32_t x_row_bytes = get_compile_time_arg_val(CT_X_ROW_BYTES);
    constexpr uint32_t NR = get_compile_time_arg_val(CT_NR);
    constexpr uint32_t relay_ring = get_compile_time_arg_val(CT_RELAY_RING);
    constexpr uint32_t relay_flags = get_compile_time_arg_val(CT_RELAY_FLAGS);
    constexpr uint32_t relay_grant_addr = get_compile_time_arg_val(CT_RELAY_GRANT);
    constexpr uint32_t flag_src = get_compile_time_arg_val(CT_FLAG_SRC);
    constexpr auto x_args = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto id_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr uint32_t w_cb = tt::CBIndex::c_0, tilized_cb = tt::CBIndex::c_2, x_rows_cb = tt::CBIndex::c_3;
    constexpr uint32_t id_cb = tt::CBIndex::c_6;
    constexpr uint32_t NP = KT / BK, piece_bytes = BK * 64, tile_bytes = 2048;
    static_assert(KT % BK == 0);

    const auto x_dram = TensorAccessor(x_args, get_arg_val<uint32_t>(RT_X), x_row_bytes);
    const auto w_dram = TensorAccessor(w_args, get_arg_val<uint32_t>(RT_WRT), tile_bytes);
    const auto id_dram = TensorAccessor(id_args, get_arg_val<uint32_t>(RT_IDS), tile_bytes);
    const uint32_t first_row_tile = get_arg_val<uint32_t>(RT_FIRST_ROW_TILE), n = get_arg_val<uint32_t>(RT_ROW_TILES);
    const uint32_t c = get_arg_val<uint32_t>(RT_C);
    volatile tt_l1_ptr uint32_t* stamps =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(RT_STAMPS));
    const uint32_t hub = get_arg_val<uint32_t>(RT_HUB), hub_x = hub & 0xFF, hub_y = hub >> 8;
    volatile tt_l1_ptr uint32_t* relay_grant = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(relay_grant_addr);
    stamps[0] = wall();

    cb_reserve_back(id_cb, EPC);
    for (uint32_t e = 0; e < EPC; ++e) {
        noc_async_read_page(c * EPC + e, id_dram, get_write_ptr(id_cb) + e * tile_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(id_cb, EPC);
    cb_reserve_back(w_cb, EPC * KT);
    const uint32_t w_l1 = get_write_ptr(w_cb);
    uint32_t w_pieces = 0;  // (W_r^T pieces pushed)

    // my x pieces in stream order: q -> row tile q / my_pieces, piece c + GS (q % my_pieces)
    const uint32_t my_pieces = c < NP ? (NP - c + GS - 1) / GS : 0;  // (a row tile)
    const uint32_t total = n * my_pieces;
    auto stream_index = [&](uint32_t q) { return (q / my_pieces) * NP + c + GS * (q % my_pieces); };
    uint32_t n_read = 0, n_relayed = 0, t_x_read = 0, t_grant_wait = 0, last = wall();
    bool grant_wait = false;
    bool started = false;
    while (n_relayed < total || w_pieces < NP) {
        if (w_pieces < NP && (w_pieces == 0 || n_read > 0 || total == 0)) {  // (W_r^T piece w_pieces)
            for (uint32_t k = w_pieces * BK; k < (w_pieces + 1) * BK; ++k) {
                for (uint32_t e = 0; e < EPC; ++e) {
                    noc_async_read_page((c * EPC + e) * KT + k, w_dram, w_l1 + (k * EPC + e) * tile_bytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(w_cb, BK * EPC);
            if (++w_pieces == NP) {
                stamps[5] = wall();
            }
        }
        {
            const uint32_t now = wall();
            t_grant_wait += grant_wait ? now - last : 0;
            last = now;
            grant_wait = false;
        }
        // x read: piece n_read's 32 row pieces -> CB 3
        if (n_read < total && cb_pages_reservable_at_back(x_rows_cb, BK)) {
            const uint32_t s = stream_index(n_read), r = first_row_tile + s / NP, col = (s % NP) * piece_bytes;
            cb_reserve_back(x_rows_cb, BK);
            uint32_t l1 = get_write_ptr(x_rows_cb);
            for (uint32_t j = 0; j < 32; ++j, l1 += piece_bytes) {
                noc_async_read(x_dram.get_noc_addr(r * 32 + j, col), l1, piece_bytes);
            }
            const uint32_t a = wall();
            noc_async_read_barrier();
            t_x_read += wall() - a;
            last += wall() - a;  // (the read wait is not counted as a grant wait)
            cb_push_back(x_rows_cb, BK);
            ++n_read;
        }
        if (n_relayed < n_read && !started) {
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6)), 1);
            started = true;
        }
        // relay: the tilized piece n_relayed (CB 2) -> the hub's relay slot, then its flag
        if (n_relayed < n_read && cb_pages_available_at_front(tilized_cb, BK)) {
            const uint32_t s = stream_index(n_relayed);
            invalidate_l1_cache();
            grant_wait = s >= NR && *relay_grant < s + 1;
            if (!grant_wait) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag_src) = s + 1;
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                    get_read_ptr(tilized_cb),
                    get_noc_addr(hub_x, hub_y, relay_ring + (s % NR) * BK * tile_bytes),
                    BK * tile_bytes);
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                    flag_src, get_noc_addr(hub_x, hub_y, relay_flags + (s % NR) * 16), 4);
                noc_async_posted_writes_flushed();  // (the piece's CB slot and the scratch word are reused)
                cb_pop_front(tilized_cb, BK);
                ++n_relayed;
            }
        }
    }
    noc_async_posted_writes_flushed();
    stamps[6] = t_x_read;
    stamps[7] = t_grant_wait;
}
