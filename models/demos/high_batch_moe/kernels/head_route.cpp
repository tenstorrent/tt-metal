// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The head's NCRISC (head.py; NOC1: the group's multicasts and unicasts, the exchange, posted DRAM writes; no DRAM
// reads). Core c of a router group of GS cores: a column segment, one NOC1 multicast rectangle, its hub (group core
// hub) at the rectangle's NOC1 start end. Group row tile i's owner is group core i % GS. x comes in pieces s (BK K
// tiles of a row tile, in stream order s = NP i + p), each tilized by its producer core and written into the hub's
// relay ring (head_reader.cpp). Flag and credit words are 16 B apart (flag_word). A non-blocking loop over five queues:
//   x ring: push piece s (CB 1) once slot s % NX's flag reads s + 1; the count of pieces the compute has popped goes
//      into my word of the hub's x_progress;
//   hub relay (the hub only): piece s from relay slot s % NR, once that slot's flag reads s + 1, into slot s % NX of
//      every group core's x ring, linked, then the flag s + 1 as a 4-B multicast write through the same command buffer
//      (it lands after the payload and closes the linked path). Piece s waits until every group core has popped piece
//      s - NX and until piece s - 2 has landed here (at most two multicasts in flight). Then the relay slot is free
//      for piece s + NR: s + NR + 1 into its producer's relay grant word (downward on NOC1);
//   run tiles: my run tile of each row tile i (CB 4) into slot (i / GS) % NG of the owner's gather ring at tile c,
//      once the owner's credit word in my gather_credits reads i / GS + 1; once the write is acknowledged, + 1 on the
//      owner's gather_arrivals;
//   gather (owner): credits - my n-th owned row tile's gather slot is free once the compute has popped owned row tile
//      n - NG: then n + 1 into my word of every group core's gather_credits; arrivals - gather_arrivals at
//      GS (n + 1) -> push the slot (CB 5);
//   weights and records (owner), per owned row tile: the top-K keys (CB 7) and the gate weights (CB 8: exp of the
//      picks' logits normalized on the compute's SFPU), a token a column: each token's w row (16 fp32 words) to w
//      page t (posted);
//      records t | k << 16 | e << 20. With HEAD_EAST_LANES (layer side_rows; bit g: lane g's cores on the chip's east
//      half, lane e % HEAD_G) expert k gets slot k' instead (w (t, k'), records t | k' << 16 | e << 20): a slot whose
//      result row t S + k' sits on a DRAM bank of its lane's half (0-3 west, 4-7 east), or a free one of the other.
//      TOKENS_A_PASS tokens a pass, so the weight rows and records do not hold up the other queues (the x ring and
//      its credits feed the group's lockstep: the soft-float weights this loop once made stalled it, 3.57 -> 2.68 ms).
// A launch starts with this core's state words zeroed (flags, credits, the exchange's counts_in / offsets_in /
// go_in: their L1 is another program's between launches), then a barrier over the chip (semaphores 5, 6; the BRISC
// waits for its go too) before anything is sent. At the end a barrier over the chip (every core's multicasts and
// gathers done, the compute done with W_r^T, whose L1 the exchange's staging and slice buffers reuse), the state
// words zeroed again, then the exchange (head_exchange.hpp).
// Arguments: kernel_args.HEAD_ROUTE_RT / HEAD_ROUTE_RT_TAIL / HEAD_ROUTE_CT (and head_exchange.hpp's).
//   RT_ME: me (core id on the chip), RT_FIRST_ROW_TILE: the group's first row tile, RT_ROW_TILES: its row tiles,
//     RT_C: c, RT_T: T, RT_W: w, RT_TOKEN_LISTS: token lists, RT_ROW_LISTS: result-row lists, RT_COUNTS: counts,
//     RT_FENCE: fence (DRAM addresses), RT_STAMPS: stamps (2: loop done, 3: records written, 4: slice done, 63: end;
//     wall-clock cycles: 20 x multicasts issue to sent, 21 tilized x pieces in the relay waiting for credits / the
//     stream order (the hub), 22 run tiles waiting for the owner's credit, 23 in the weights and records),
//     RT_LOGITS: the debug logits' address (placeholder, see CT), RT_MCAST_START_X .. RT_MCAST_END_Y: the group's
//     NOC1 multicast rectangle (start x, y, end x, y), RT_HUB: the hub's group index, RT_XY + m: group core m's NoC
//     x | y << 8, RT_XY + GS + k: chip core k's, RT_TAIL_SCRATCH + GS + NC the record scratch (DRAM address),
//     RT_TAIL_SCRATCH_BYTES + GS + NC its page bytes.
//   CT: head_exchange.hpp's, then CT_BK, CT_NX (x ring slots), CT_KT, CT_GS, CT_NG (gather ring slots), CT_X_RING: x
//     ring, CT_X_FLAGS: x flags, CT_X_PROGRESS: x_progress, CT_GATHER_CREDITS: gather_credits, CT_GATHER_ARRIVALS:
//     gather_arrivals, CT_GATHER_RING: gather ring, CT_ID_MASK: id mask (the key's expert id bits), CT_RTX: row tiles
//     of x (unused), CT_NR (relay slots), CT_RELAY_RING: relay ring, CT_RELAY_FLAGS: relay flags, CT_RELAY_GRANT:
//     relay grant, then CT_LOGITS_ACCESSOR: TensorAccessorArgs of a debug logits tensor: a placeholder the host still
//     passes (an accessor is built from RT_LOGITS but nothing is written).
// Semaphores: 0, 1 (the exchange), 2 (the end barrier's count, core 0), 3 (its go), 4 (the multicast flag's source
// word), 5 (the start barrier's count, core 0), 6 (its go).
#include "head_exchange.hpp"
#include "mclink.hpp"

void kernel_main() {
    using namespace wsr;
    constexpr uint32_t ct0 = ct_end;
#ifdef HEAD_EAST_LANES
    uint32_t west_slots[8];  // [t S mod 8]: bit q set if result row t S + q sits on DRAM banks 0-3 (west)
    for (uint32_t b = 0; b < 8; ++b) {
        west_slots[b] = 0;
        for (uint32_t q = 0; q < S; ++q) {
            west_slots[b] |= ((b + q) % 8 < 4 ? 1u : 0u) << q;
        }
    }
#endif
    constexpr uint32_t BK = get_compile_time_arg_val(ct0 + CT_BK);
    constexpr uint32_t NX = get_compile_time_arg_val(ct0 + CT_NX);
    constexpr uint32_t KT = get_compile_time_arg_val(ct0 + CT_KT);
    constexpr uint32_t GS = get_compile_time_arg_val(ct0 + CT_GS);
    constexpr uint32_t NG = get_compile_time_arg_val(ct0 + CT_NG);
    constexpr uint32_t x_ring = get_compile_time_arg_val(ct0 + CT_X_RING);
    constexpr uint32_t x_flags = get_compile_time_arg_val(ct0 + CT_X_FLAGS);
    constexpr uint32_t x_progress = get_compile_time_arg_val(ct0 + CT_X_PROGRESS);
    constexpr uint32_t gather_credits = get_compile_time_arg_val(ct0 + CT_GATHER_CREDITS);
    constexpr uint32_t gather_arrivals = get_compile_time_arg_val(ct0 + CT_GATHER_ARRIVALS);
    constexpr uint32_t gather_ring = get_compile_time_arg_val(ct0 + CT_GATHER_RING);
    constexpr uint32_t id_mask = get_compile_time_arg_val(ct0 + CT_ID_MASK);
    constexpr uint32_t NR = get_compile_time_arg_val(ct0 + CT_NR);
    constexpr uint32_t relay_ring = get_compile_time_arg_val(ct0 + CT_RELAY_RING);
    constexpr uint32_t relay_flags = get_compile_time_arg_val(ct0 + CT_RELAY_FLAGS);
    constexpr uint32_t relay_grant = get_compile_time_arg_val(ct0 + CT_RELAY_GRANT);
    constexpr auto logits_args = TensorAccessorArgs<ct0 + CT_LOGITS_ACCESSOR>();
    constexpr uint32_t W_ROW_BYTES = 64, W_PAGE_BYTES = 64;
    constexpr uint32_t NP = KT / BK, BF16_TILE = 2048, FP32_TILE = 4096;
    constexpr uint32_t x_ring_cb = tt::CBIndex::c_1, run_cb = tt::CBIndex::c_4;
    constexpr uint32_t gather_cb = tt::CBIndex::c_5, keys_cb = tt::CBIndex::c_7, exp_cb = tt::CBIndex::c_8;
    constexpr uint32_t RUN_TRID = 0xC;  // (the run tile writes' transaction id)

    const uint32_t me = get_arg_val<uint32_t>(RT_ME), first_row_tile = get_arg_val<uint32_t>(RT_FIRST_ROW_TILE);
    const uint32_t n = get_arg_val<uint32_t>(RT_ROW_TILES);
    const uint32_t c = get_arg_val<uint32_t>(RT_C), T = get_arg_val<uint32_t>(RT_T);
    const auto w_out = TensorAccessor(w_args, get_arg_val<uint32_t>(RT_W), W_PAGE_BYTES);
    volatile tt_l1_ptr uint32_t* stamps = p<uint32_t>(get_arg_val<uint32_t>(RT_STAMPS));
    [[maybe_unused]] const auto logits_out = TensorAccessor(logits_args, get_arg_val<uint32_t>(RT_LOGITS), FP32_TILE);
    const uint32_t mcast_x0 = get_arg_val<uint32_t>(RT_MCAST_START_X),
                   mcast_y0 = get_arg_val<uint32_t>(RT_MCAST_START_Y);
    const uint32_t mcast_x1 = get_arg_val<uint32_t>(RT_MCAST_END_X), mcast_y1 = get_arg_val<uint32_t>(RT_MCAST_END_Y);
    const uint32_t hub = get_arg_val<uint32_t>(RT_HUB);
    auto group_noc_addr = [&](uint32_t m, uint32_t addr) {  // group core m's NoC address of L1 addr
        const uint32_t v = get_arg_val<uint32_t>(RT_XY + m);
        return get_noc_addr(v & 0xFF, v >> 8, addr);
    };
    auto core_noc_addr = [&](uint32_t k, uint32_t addr) {  // chip core k's
        const uint32_t v = get_arg_val<uint32_t>(RT_XY + GS + k);
        return get_noc_addr(v & 0xFF, v >> 8, addr);
    };
    auto flag_word = [](uint32_t base, uint32_t i) -> volatile tt_l1_ptr uint32_t& {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16);
    };
    const uint32_t flag_src_addr = get_semaphore(4);
    volatile tt_l1_ptr uint32_t* flag_src = p<uint32_t>(flag_src_addr);

    {  // the start: my state words zeroed, then a barrier over the chip
        for (uint32_t i = 0; i < NX; ++i) {
            flag_word(x_flags, i) = 0;
        }
        for (uint32_t m = 0; m < GS; ++m) {
            flag_word(x_progress, m) = 0;
            flag_word(gather_credits, m) = 0;
        }
        flag_word(gather_arrivals, 0) = 0;
        for (uint32_t i = 0; i < NR; ++i) {
            flag_word(relay_flags, i) = 0;
        }
        flag_word(relay_grant, 0) = 0;
        for (uint32_t i = 0; i < NC * EPOP; ++i) {
            p<uint32_t>(counts_in)[i] = 0;
        }
        for (uint32_t i = 0; i < NOWN * EPOP; ++i) {
            p<uint32_t>(offsets_in)[i] = 0;
        }
        for (uint32_t i = 0; i < 4; ++i) {
            p<uint32_t>(go_in)[i] = 0;
        }
        const uint32_t count = get_semaphore(5), go = get_semaphore(6);
        noc_semaphore_inc(core_noc_addr(0, count), 1);
        noc_async_atomic_barrier();
        if (me == 0) {
            noc_semaphore_wait(p<uint32_t>(count), NC);
            for (uint32_t k = 0; k < NC; ++k) {
                noc_inline_dw_write(core_noc_addr(k, go), 1);
            }
            noc_async_write_barrier();
        }
        noc_semaphore_wait(p<uint32_t>(go), 1);
    }
    const uint32_t n_pieces = n * NP;
    const uint32_t n_owned = n > c ? (n - c + GS - 1) / GS : 0;
    // x ring
    uint32_t x_pushed = 0, x_credit = 0, x_popped = 0;
    const uintptr_t x_acked_reg = (uintptr_t)get_cb_tiles_acked_ptr(x_ring_cb);
    uint16_t x_acked = (uint16_t)reg_read(x_acked_reg);
    // hub relay (n_pieces: not the hub, nothing to send)
    uint32_t hub_sent = c == hub ? 0 : n_pieces;
    McastGate mgate;
    // run tiles
    uint32_t run_sent = 0;
    bool run_in_flight = false;
    // gather
    uint32_t gather_credited = 0, gather_pushed = 0, gather_popped = 0;
    const uintptr_t gather_acked_reg = (uintptr_t)get_cb_tiles_acked_ptr(gather_cb);
    uint16_t gather_acked = (uint16_t)reg_read(gather_acked_reg);
    // weights and records
    constexpr uint32_t TOKENS_A_PASS = 4;
    uint32_t w_done = 0, w_col = 0, n_records = 0, t_weights = 0;

    uint32_t t_mcast = 0, t_credit_wait = 0, t_run_credit_wait = 0, last = wall();
    bool credit_wait = false, run_credit_wait = false;
    while (x_pushed < n_pieces || x_credit < n_pieces || hub_sent < n_pieces || run_sent < n ||
           gather_pushed < n_owned || w_done < n_owned) {
        {
            const uint32_t now = wall();
            t_credit_wait += credit_wait ? now - last : 0;
            t_run_credit_wait += run_credit_wait ? now - last : 0;
            last = now;
            credit_wait = run_credit_wait = false;
        }
        // ---- x ring
        if (x_pushed < n_pieces && cb_pages_reservable_at_back(x_ring_cb, BK)) {
            invalidate_l1_cache();
            if (flag_word(x_flags, x_pushed % NX) >= x_pushed + 1) {
                cb_reserve_back(x_ring_cb, BK);
                cb_push_back(x_ring_cb, BK);
                ++x_pushed;
            }
        }
        {
            const uint16_t a = (uint16_t)reg_read(x_acked_reg);
            x_popped += (uint16_t)(a - x_acked);
            x_acked = a;
            if (x_credit < x_popped / BK) {
                x_credit = x_popped / BK;
                noc_inline_dw_write(group_noc_addr(hub, x_progress + c * 16), x_credit);
            }
        }
        // ---- hub relay
        if (hub_sent < n_pieces) {
            const uint32_t s = hub_sent;
            invalidate_l1_cache();
            if (flag_word(relay_flags, s % NR) >= s + 1) {
                bool ok = s < 2 || flag_word(x_flags, (s - 2) % NX) >= s - 1;
                if (ok && s >= NX) {
                    for (uint32_t m = 0; m < GS && ok; ++m) {
                        ok = flag_word(x_progress, m) >= s - NX + 1;
                    }
                }
                credit_wait = !ok;
                if (ok && mgate.ready(noc_index)) {  // (BH-85, mclink.hpp: the previous chain acknowledged)
                    const uint32_t a = wall();
                    const uint32_t src = relay_ring + (s % NR) * BK * BF16_TILE;
                    const uint32_t dst = x_ring + (s % NX) * BK * BF16_TILE;
                    if constexpr (GS == 1) {
                        noc_async_write(src, get_noc_addr(my_x[noc_index], my_y[noc_index], dst), BK * BF16_TILE);
                        noc_async_write_barrier();
                        flag_word(x_flags, s % NX) = s + 1;
                    } else {
                        *flag_src = s + 1;
                        if constexpr (WS_MC_LINKED) {
                            noc_async_writes_flushed();
                        }
                        noc_async_write_multicast_loopback_src(
                            src,
                            get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, dst),
                            BK * BF16_TILE,
                            GS,
                            true /*linked*/);
                        noc_async_write_multicast_loopback_src(
                            flag_src_addr,
                            get_noc_multicast_addr(mcast_x0, mcast_y0, mcast_x1, mcast_y1, x_flags + (s % NX) * 16),
                            4,
                            GS,
                            false);
                        mgate.issued(noc_index);
                        noc_async_writes_flushed();
                    }
                    if (s + NR < n_pieces) {  // (piece s + NR's producer: group core (its piece index) % GS)
                        noc_inline_dw_write(group_noc_addr(((s + NR) % NP) % GS, relay_grant), s + NR + 1);
                    }
                    t_mcast += wall() - a;
                    ++hub_sent;
                }
            }
        }
        // ---- run tiles
        if (run_in_flight) {
            if (ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, RUN_TRID)) {
                noc_semaphore_inc(group_noc_addr(run_sent % GS, gather_arrivals), 1);
                cb_pop_front(run_cb, 1);
                ++run_sent;
                run_in_flight = false;
            }
        } else if (run_sent < n && cb_pages_available_at_front(run_cb, 1)) {
            const uint32_t owner = run_sent % GS, owned_index = run_sent / GS;
            invalidate_l1_cache();
            run_credit_wait = flag_word(gather_credits, owner) < owned_index + 1;
            if (!run_credit_wait) {
                noc_async_write_one_packet_with_trid(
                    get_read_ptr(run_cb),
                    group_noc_addr(owner, gather_ring + ((owned_index % NG) * GS + c) * FP32_TILE),
                    FP32_TILE,
                    RUN_TRID);
                noc_async_write_set_trid(0);
                run_in_flight = true;
            }
        }
        // ---- gather
        {
            const uint16_t a = (uint16_t)reg_read(gather_acked_reg);
            gather_popped += (uint16_t)(a - gather_acked);
            gather_acked = a;
            while (gather_credited < n_owned && gather_credited < gather_popped / GS + NG) {
                for (uint32_t m = 0; m < GS; ++m) {
                    noc_inline_dw_write(group_noc_addr(m, gather_credits + c * 16), gather_credited + 1);
                }
                ++gather_credited;
            }
            if (gather_pushed < gather_credited) {
                invalidate_l1_cache();
                if (flag_word(gather_arrivals, 0) >= GS * (gather_pushed + 1)) {
                    cb_reserve_back(gather_cb, GS);
                    cb_push_back(gather_cb, GS);
                    ++gather_pushed;
                }
            }
        }
        // ---- weights and records
        if (w_done < n_owned && cb_pages_available_at_front(keys_cb, 1) && cb_pages_available_at_front(exp_cb, 1)) {
            const uint32_t a = wall();
            const uint32_t r = first_row_tile + c + w_done * GS;
            volatile tt_l1_ptr uint32_t* keys = p<uint32_t>(get_read_ptr(keys_cb));
            volatile tt_l1_ptr uint32_t* exps = p<uint32_t>(get_read_ptr(exp_cb));
            const uint32_t col_end = w_col + TOKENS_A_PASS < 32 ? w_col + TOKENS_A_PASS : 32;
            for (uint32_t col = w_col; col < col_end && r * 32 + col < T; ++col) {
                const uint32_t t = r * 32 + col;
                uint32_t slot[K];
#ifdef HEAD_EAST_LANES
                {  // (side_rows) expert k's result row t S + slot on a DRAM bank of the half its lane runs on
                    static_assert(NUM_DRAM_BANKS == 8 && S == K && S <= 16);
                    uint32_t fr[2] = {west_slots[(t * S) % 8], 0}, left = 0;  // free slots: west, east banks
                    fr[1] = ((1u << S) - 1) & ~fr[0];
                    for (uint32_t k = 0; k < K; ++k) {
                        uint32_t& f = fr[HEAD_EAST_LANES >> ((keys[at(k, col)] & id_mask) % HEAD_G) & 1];
                        if (f) {
                            slot[k] = __builtin_ctz(f);
                            f &= f - 1;
                        } else {
                            left |= 1u << k;
                        }
                    }
                    for (; left; left &= left - 1) {  // (its half's slots taken: a free one of the other)
                        uint32_t& f = fr[fr[0] ? 0 : 1];
                        slot[__builtin_ctz(left)] = __builtin_ctz(f);
                        f &= f - 1;
                    }
                }
#else
                for (uint32_t k = 0; k < K; ++k) {
                    slot[k] = k;
                }
#endif
                volatile tt_l1_ptr uint32_t* w_row = p<uint32_t>(w_staging + col * W_ROW_BYTES);
                for (uint32_t k = 0; k < 16; ++k) {
                    w_row[k] = 0;
                }
                for (uint32_t k = 0; k < K; ++k) {
                    w_row[slot[k]] = exps[at(k, col)];
                }
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                    w_staging + col * W_ROW_BYTES,
                    w_out.get_noc_addr(t * W_ROW_BYTES / W_PAGE_BYTES, t * W_ROW_BYTES % W_PAGE_BYTES),
                    W_ROW_BYTES);
                for (uint32_t k = 0; k < K; ++k) {
                    p<uint32_t>(records)[n_records++] = t | slot[k] << 16 | (keys[at(k, col)] & id_mask) << 20;
                }
            }
            w_col = col_end;
            if (w_col == 32 || r * 32 + w_col >= T) {
                noc_async_posted_writes_flushed();  // (the w staging rows are rewritten for the next row tile)
                cb_pop_front(keys_cb, 1);
                cb_pop_front(exp_cb, 1);
                ++w_done;
                w_col = 0;
            }
            t_weights += wall() - a;
        }
    }
    noc_async_write_barrier();
    noc_async_posted_writes_flushed();
    stamps[2] = wall();
    stamps[20] = t_mcast;
    stamps[21] = t_credit_wait;
    stamps[22] = t_run_credit_wait;
    stamps[23] = t_weights;

    // ---- the end barrier: every core's group traffic done, then my state words zeroed for the next launch
    const uint32_t count = get_semaphore(2), go = get_semaphore(3);
    noc_semaphore_inc(core_noc_addr(0, count), 1);
    noc_async_atomic_barrier();
    if (me == 0) {
        noc_semaphore_wait(p<uint32_t>(count), NC);
        for (uint32_t k = 0; k < NC; ++k) {
            noc_inline_dw_write(core_noc_addr(k, go), 1);
        }
        noc_async_write_barrier();
    }
    noc_semaphore_wait(p<uint32_t>(go), 1);
    for (uint32_t i = 0; i < NX; ++i) {
        flag_word(x_flags, i) = 0;
    }
    for (uint32_t m = 0; m < GS; ++m) {
        flag_word(x_progress, m) = 0;
        flag_word(gather_credits, m) = 0;
    }
    flag_word(gather_arrivals, 0) = 0;
    for (uint32_t i = 0; i < NR; ++i) {
        flag_word(relay_flags, i) = 0;
    }
    flag_word(relay_grant, 0) = 0;

    exchange(
        me,
        n_records,
        T,
        core_noc_addr,
        get_arg_val<uint32_t>(RT_TOKEN_LISTS),
        get_arg_val<uint32_t>(RT_ROW_LISTS),
        get_arg_val<uint32_t>(RT_COUNTS),
        get_arg_val<uint32_t>(RT_FENCE),
        get_arg_val<uint32_t>(RT_TAIL_SCRATCH + GS + NC),
        get_arg_val<uint32_t>(RT_TAIL_SCRATCH_BYTES + GS + NC),
        stamps);
}
