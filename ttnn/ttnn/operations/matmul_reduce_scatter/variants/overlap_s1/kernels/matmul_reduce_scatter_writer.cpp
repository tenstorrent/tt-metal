// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): the resident operand, the outputs and the port hand-over.
//
// mcast_resident_kblocks: the operand every piece of a half shares (A for scatter -1, W for -2) when it fits L1: the
//   first entry reads and multicasts it window by window (kernel_lib Mcast channel); later entries re-push the same
//   windows without data (the CB holds exactly one panel, so the FIFO revisits the same addresses). The streamed
//   operand is the reader's (NCRISC, NoC0). Carve-out (Perf 1, measured): when neither operand fits resident, A stays
//   here as a streamed operand (read every entry, NoC1) and only W goes to the reader: both streams on one RISC were
//   25% slower on kimi_k3_dense_ffn_down_packed4.
// Between windows, and blocking at the end of each entry:
//   store_output (the owner's pieces, ROLE_FINAL): the valid rows x cols of the finished slot to the output tensor(s),
//     split by column into the two outputs of a split call. When it blocks (the call's end), it writes each valid row
//     as soon as the finish packed it (the finish pushes cb_finished one tile at a time), not after the whole slot.
//     The LAST entry (always the owner's) is shared with the reader (output_tail): its writes are the tail of the call
//     (the whole chip's output after the last matmul), NoC1 alone measured link-bound, and the reader (NCRISC, NoC0)
//     is idle by then. Both walk the valid tiles in row-major order, claiming the next index t from one L1 word
//     (SEM_OUT_CLAIM: read t, store t + 1, wait until t is packed, write t) until it reaches vr x vc. A race can make
//     both write one tile (the same bytes to the same page: harmless) but never skips one (every claim stores a value
//     read + 1). The reader claims only with fewer than 2 of its writes unacked: NoC0 writes to DRAM drain ~1.7x slower
//     here (x-first east, then along the DRAM columns), so its share follows its completion rate, and this kernel
//     takes the rest. After its write barrier the reader sets SEM_OUT_DONE; this kernel then resets both words and
//     pops the slot (cb_finished keeps one consumer).
//   hand_to_port (a chain start or relay): increment the port's handoff counter of this core's half as soon as the
//     slot is finished; the port pulls the slot and acks on this core's consumed counter of that direction, and only
//     then is the slot popped (FIFO order).
//
// Resident A, entry 0 (head_entry0 split streams): the A line (a grid row across both halves when they hold the same A
// rows, else a row inside a half) carries S senders (host act_lines: 2, the line's east end and the east end of its
// west half; 1 on a one-core line), one fixed-sender channel each ("act", "act1": Flag signal, no readiness handshake:
// at entry 0 every window slot of the panel is free on every core). Sender s reads part s of every window (tiles
// [s T / S, (s + 1) T / S) of the window's T = bm x kb) and multicasts it with the flag value blk + 1 (monotone: a
// receiver waits for >= its window and never resets it), on its own: no part waits for another sender's part or for
// the line's acks (the rotating senders' round chain: receive, acks, multicast, ~1.4 us per round on kimi_k31). One
// part in flight per sender: the next window's part is issued right after this one's multicast; window 1's part waits
// until this core's first W window has landed (entry 0's first K-block waits for A window 0 and W window 0, and A's
// window-1 reads slow the W feed's first window down). On NoC1 (west / north) a multicast from the line's east end
// never wraps the row: senders at in-line 0 and gn / 2 (both paths wrapping the row through the other half's line)
// measured 20-46 us multicast stalls on glm53 packed4.
//
// entry0_a_interleave (head = 2): compute runs entries 0 and 1 K-block interleaved from the one A panel and pops it
// once after both, so the panel is pushed once for the head (entry 0's load) and re-pushed from entry 2 on.
//
// Raw-API note: the handoff (remote semaphore increment, consumed ack) has no helper; the multicast uses the
// kernel_lib Mcast helper (resident A: fixed-sender Flag channels read with observe_signal); the output writes are
// plain TensorAccessor page writes; the entry-0 yield reads the W CB's received-tiles register (the reader's CB, only
// read here: no helper observes another kernel's CB).

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/overlap_s1/kernels/matmul_reduce_scatter_common.hpp"
using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_act_window = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight_window = get_compile_time_arg_val(1);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(2);
    constexpr uint32_t Kt = get_compile_time_arg_val(3);
    constexpr uint32_t Nt = get_compile_time_arg_val(4);
    constexpr uint32_t kb = get_compile_time_arg_val(5);
    constexpr uint32_t nkb = get_compile_time_arg_val(6);
    constexpr uint32_t bm = get_compile_time_arg_val(7);
    constexpr uint32_t bn = get_compile_time_arg_val(8);
    constexpr uint32_t P = get_compile_time_arg_val(9);
    constexpr uint32_t num_entries = get_compile_time_arg_val(10);
    constexpr bool act_here = get_compile_time_arg_val(11) != 0;  // A is this kernel's (resident, or both streamed)
    constexpr bool wgt_here = get_compile_time_arg_val(12) != 0;  // W is this kernel's (resident)
    constexpr uint32_t act_tile_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t wgt_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t handoff_depth = get_compile_time_arg_val(15);
    constexpr uint32_t out_width = get_compile_time_arg_val(16);    // output width in tiles (both parts of a split)
    constexpr uint32_t split_width = get_compile_time_arg_val(17);  // first output's width in tiles (= out_width: none)
    constexpr bool act_resident = get_compile_time_arg_val(18) != 0;  // read once (first entry), re-pushed after
    constexpr bool wgt_resident = get_compile_time_arg_val(19) != 0;
    constexpr uint32_t head = get_compile_time_arg_val(20);  // entries sharing the first A panel push (1: none)
    constexpr auto act_args = TensorAccessorArgs<21>();
    constexpr auto wgt_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto out_lo_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto out_hi_args = TensorAccessorArgs<out_lo_args.next_compile_time_args_offset()>();
    constexpr uint32_t sem_out_claim = get_compile_time_arg_val(out_hi_args.next_compile_time_args_offset());
    constexpr uint32_t sem_out_done = get_compile_time_arg_val(out_hi_args.next_compile_time_args_offset() + 1);
    constexpr auto mc_act =
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    constexpr auto mc_wgt =
        McastArgs<get_named_compile_time_arg_val("wgt_ct_offset"), get_named_compile_time_arg_val("wgt_rt_offset")>();

    constexpr uint32_t act_win = bm * kb, wgt_win = kb * bn;
    constexpr uint32_t act_win_bytes = act_win * act_tile_bytes, wgt_win_bytes = wgt_win * wgt_tile_bytes;
    constexpr uint32_t out_tile_bytes = 2048;
    constexpr uint32_t hi_width = out_width - split_width;
    constexpr uint32_t ROLE_FINAL = mrs::ROLE_FINAL;
    constexpr uint32_t table_base = 6;

    const uint32_t act_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wgt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t out_lo_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_hi_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t block_row0 = get_common_arg_val<uint32_t>(4);
    const uint32_t block_col0 = get_common_arg_val<uint32_t>(5);

    const uint32_t half = get_arg_val<uint32_t>(0);
    const uint32_t band_i = get_arg_val<uint32_t>(1);
    const uint32_t band_j = get_arg_val<uint32_t>(2);
    const uint32_t port_xy[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};

    const auto act = TensorAccessor(act_args, act_addr, act_tile_bytes);
    const auto wgt = TensorAccessor(wgt_args, wgt_addr, wgt_tile_bytes);
    const auto out_lo = TensorAccessor(out_lo_args, out_lo_addr, out_tile_bytes);
    const auto out_hi = TensorAccessor(out_hi_args, out_hi_addr, out_tile_bytes);

    // the port's handoff counter of this half (program semaphore id = half on the port cores), this core's consumed
    // acks (ids 0 / 1 = directions E / W)
    const uint32_t handoff_sem = get_semaphore(half);
    volatile tt_l1_ptr uint32_t* consumed[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1))};

    Noc noc;
    auto act_sender = mc_act.optional_sender(noc);
    auto act_receiver = mc_act.optional_receiver(noc);
    auto wgt_sender = mc_wgt.optional_sender(noc);
    auto wgt_receiver = mc_wgt.optional_receiver(noc);
    const bool act_send = act_here && mc_act.can_send();
    const bool wgt_send = wgt_here && mc_wgt.can_send();

    const uint32_t entry0 = table_base + half * num_entries * 3;

    // ---- resident A, entry 0: split streams (head_entry0) ----
    constexpr bool act_ahead = act_here && act_resident;
    constexpr auto mc_act1 =
        McastArgs<get_named_compile_time_arg_val("act1_ct_offset"), get_named_compile_time_arg_val("act1_rt_offset")>();
    auto act1_sender = mc_act1.optional_sender(noc);
    constexpr uint32_t act_S = act_ahead && mc_act1.active ? 2 : 1;  // senders per A line
    const uint32_t act_base = get_write_ptr(cb_act_window);          // nothing pushed yet: the panel's first window
    // this core's part (act_S: a receiver only)
    const uint32_t my_s =
        !act_ahead ? act_S : (mc_act.can_send() ? 0 : ((act_S == 2 && mc_act1.can_send()) ? 1 : act_S));
    auto part_lo = [](uint32_t s) -> uint32_t { return s * act_win / act_S; };
    // this sender's part of window blk (rows past the band are not read; the multicast carries the whole part)
    auto issue_part = [&](const mrs::Entry& en, uint32_t blk) {
        const uint32_t row0 = en.row_off + band_i * bm, nrows = mrs::band_valid(en.rows, band_i, bm);
        const uint32_t l1 = act_base + blk * act_win_bytes;
        uint32_t rr = part_lo(my_s) / kb, k = part_lo(my_s) % kb;
        for (uint32_t t = part_lo(my_s); t < part_lo(my_s + 1); ++t) {
#if !defined(MRS_ABL_NOACT)  // MRS_ABL=noact: A's DRAM reads go (ablation only)
            if (rr < nrows) {
                noc_async_read_page((row0 + rr) * Kt + blk * kb + k, act, l1 + t * act_tile_bytes);
            }
#endif
            if (++k == kb) {
                k = 0;
                ++rr;
            }
        }
    };
    if constexpr (act_ahead) {
        if (my_s < act_S) {
            issue_part(mrs::entry(table_base, half, num_entries, 0), 0);
        }
    }
    // Slots handed to a port and not yet popped, oldest first (at most the handoff depth).
    uint32_t pend_dir[handoff_depth];
    uint32_t pend_need[handoff_depth];
    uint32_t pend_head = 0, npend = 0;
    uint32_t handed[2] = {0, 0};
    uint32_t next_out = 0;  // the next entry whose finished slot is to be stored / handed over

    volatile tt_l1_ptr uint32_t* out_claim =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_out_claim));
    volatile tt_l1_ptr uint32_t* out_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_out_done));
    // stream: the slot is at the front and may still be packing (the finish pushes it tile by tile); wait per row
    // (shared: per tile) before writing it
    auto store_final = [&](uint32_t e, bool stream) {
        MaybeDeviceZoneScope("WR-OUTPUT");
        const uint32_t w0 = get_common_arg_val<uint32_t>(entry0 + 3 * e);
        const uint32_t w1 = get_common_arg_val<uint32_t>(entry0 + 3 * e + 1);
        const uint32_t row_off = w0 & 0xFFFF, col_off = w0 >> 16;
        const uint32_t rows = w1 & 0xFFFF, cols = w1 >> 16;
        const uint32_t r_lo = band_i * bm, c_lo = band_j * bn;
        const uint32_t vr = rows > r_lo ? ((rows - r_lo) < bm ? (rows - r_lo) : bm) : 0;
        const uint32_t vc = cols > c_lo ? ((cols - c_lo) < bn ? (cols - c_lo) : bn) : 0;
        const uint32_t rptr = get_read_ptr(cb_finished);
        auto write_tile = [&](uint32_t r, uint32_t c) {
            const uint32_t orow = row_off + r_lo + r - block_row0;
            const uint32_t ocol = col_off + c_lo + c - block_col0;
            const uint32_t src = rptr + (r * bn + c) * out_tile_bytes;
            if (ocol < split_width) {
                noc_async_write_page(orow * split_width + ocol, out_lo, src);
            } else {
                noc_async_write_page(orow * hi_width + (ocol - split_width), out_hi, src);
            }
        };
        const bool shared = e == num_entries - 1;
        if (shared) {
            const uint32_t n = vr * vc;
            while (true) {
                invalidate_l1_cache();
                const uint32_t t = *out_claim;
                if (t >= n) {
                    break;
                }
                *out_claim = t + 1;
                const uint32_t r = t / vc, c = t - r * vc;
                if (stream) {
                    cb_wait_front(cb_finished, r * bn + c + 1);
                }
                write_tile(r, c);
            }
        } else {
            for (uint32_t r = 0; r < vr; ++r) {
                if (stream) {
                    cb_wait_front(cb_finished, r * bn + vc);
                }
                for (uint32_t c = 0; c < vc; ++c) {
                    write_tile(r, c);
                }
            }
        }
        noc_async_write_barrier();
        if (shared) {  // the reader's share written (its barrier passed): then the words reset and the slot goes
            MaybeDeviceZoneScope("WR-OUT-WAIT");
            do {
                invalidate_l1_cache();
            } while (*out_done == 0);
            *out_done = 0;
            *out_claim = 0;
        }
        if (stream) {
            cb_wait_front(cb_finished, P);  // the garbage positions too, before the slot goes
        }
        cb_pop_front(cb_finished, P);
    };

    // Hand every finished slot of entries < limit to its port (or store it) as soon as compute pushed it, and pop
    // the handed slots whose port acked (oldest first). block = false: only what is ready now (polled between W
    // K-blocks, so a piece's transport starts right after its finish, not one entry later). block = true: every entry
    // < limit is handed over / stored, popping (waiting for an ack) only when a slot must be freed.
    auto pop_oldest = [&](bool wait) -> bool {
        const uint32_t d = pend_dir[pend_head], need = pend_need[pend_head];
        invalidate_l1_cache();
        if (*consumed[d] < need) {
            if (!wait) {
                return false;
            }
            MaybeDeviceZoneScope("WR-ACK-WAIT");
            noc_semaphore_wait_min(consumed[d], need);
        }
        cb_pop_front(cb_finished, P);
        pend_head = pend_head + 1 == handoff_depth ? 0 : pend_head + 1;
        --npend;
        return true;
    };
    auto service = [&](uint32_t limit, bool block) {
        while (true) {
            while (npend > 0 && pop_oldest(false)) {
            }
            if (next_out >= limit) {
                return;
            }
            const uint32_t w2 = get_common_arg_val<uint32_t>(entry0 + 3 * next_out + 2);
            const uint32_t role = w2 & 0x3;
            if (role == ROLE_FINAL) {
                if (npend > 0) {  // a final slot is stored from the front: the handed ones before it pop first
                    if (!block) {
                        return;
                    }
                    pop_oldest(true);
                    continue;
                }
                if (!block && !cb_pages_available_at_front(cb_finished, P)) {
                    return;
                }
                store_final(next_out, block);  // blocking: start with the rows already packed
            } else {
                if (npend == handoff_depth) {  // every slot is handed: the oldest must be acked and popped first
                    if (!block) {
                        return;
                    }
                    pop_oldest(true);
                    continue;
                }
                // One handoff per direction outstanding: a port counts handoffs per half, so a core may hand it the
                // next piece only after it consumed the previous one (else a fast core's next handoff could make the
                // count while a slow core's piece is not finished).
                const uint32_t d = (w2 >> 2) & 0x1;
                invalidate_l1_cache();
                if (*consumed[d] < handed[d]) {
                    if (!block) {
                        return;
                    }
                    MaybeDeviceZoneScope("WR-ACK-WAIT");
                    noc_semaphore_wait_min(consumed[d], handed[d]);
                }
                if (!block && !cb_pages_available_at_front(cb_finished, (npend + 1) * P)) {
                    return;
                }
                cb_wait_front(cb_finished, (npend + 1) * P);
                const uint32_t xy = port_xy[d];
                noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, handoff_sem), 1);
                const uint32_t slot =
                    pend_head + npend >= handoff_depth ? pend_head + npend - handoff_depth : pend_head + npend;
                pend_dir[slot] = d;
                pend_need[slot] = ++handed[d];
                ++npend;
            }
            ++next_out;
        }
    };

    // A window may have to wait for compute, and compute may be waiting for a finished slot only this kernel frees:
    // keep handing over / popping while the window is not reservable (never block on a window with a slot to free).
    auto reserve_window = [&](uint32_t cb, uint32_t tiles, uint32_t e) {
        while (!cb_pages_reservable_at_back(cb, tiles)) {
            service(e, false);
        }
        cb_reserve_back(cb, tiles);
    };

    for (uint32_t e = 0; e < num_entries; ++e) {
        const mrs::Entry en = mrs::entry(table_base, half, num_entries, e);
        if ((act_here || wgt_here) && (e == 0 || e >= head)) {
            MaybeDeviceZoneScope("WR-RESIDENT");
            for (uint32_t blk = 0; blk < nkb; ++blk) {
                if constexpr (act_here) {
                    reserve_window(cb_act_window, act_win, e);
                    if constexpr (act_ahead) {
                        if (e == 0) {
                            const uint32_t wp = get_write_ptr(cb_act_window);  // = act_base + blk * act_win_bytes
                            if (my_s < act_S) {
                                {
                                    MaybeDeviceZoneScope("WR-A-RDWAIT");
                                    noc_async_read_barrier();  // this part landed (the only reads outstanding)
                                }
                                const uint32_t off = part_lo(my_s) * act_tile_bytes;
#if defined(MRS_ABL_NOACT)
                                const uint32_t bytes = 64;  // ablation: the signal, no payload
#else
                                const uint32_t bytes = (part_lo(my_s + 1) - part_lo(my_s)) * act_tile_bytes;
#endif
                                {
                                    MaybeDeviceZoneScope("WR-A-SEND");
                                    if (my_s == 0) {
                                        act_sender->send(wp + off, wp + off, bytes, blk + 1);
                                    } else {
                                        act1_sender->send(wp + off, wp + off, bytes, blk + 1);
                                    }
                                }
                                // W is the reader's: window 1's reads go after this core's first W window landed
                                if constexpr (!wgt_here) {
                                    if (blk == 0) {
                                        MaybeDeviceZoneScope("WR-A-YIELD");
                                        while ((uint16_t)reg_read(
                                                   (uintptr_t)get_cb_tiles_received_ptr(cb_weight_window)) < wgt_win) {
                                        }
                                    }
                                }
                                if (blk + 1 < nkb) {
                                    issue_part(en, blk + 1);
                                }
                            }
                            MaybeDeviceZoneScope("WR-A-RECV");
                            if (my_s != 0) {
                                mc_act.observe_signal(blk + 1);
                            }
                            if (act_S == 2 && my_s != 1) {
                                mc_act1.observe_signal(blk + 1);
                            }
                        }
                    } else {  // streamed A (neither operand resident): read and multicast every entry
                        const uint32_t wp = get_write_ptr(cb_act_window);
                        if (act_send) {
#if defined(MRS_ABL_NOACT)  // ablation: no A reads, the multicast handshake only
                            act_sender->send(wp, wp, 64);
#else
                            mrs::read_act_window(
                                act,
                                en.row_off + band_i * bm,
                                mrs::band_valid(en.rows, band_i, bm),
                                blk,
                                kb,
                                Kt,
                                wp,
                                act_tile_bytes);
                            noc_async_read_barrier();
                            act_sender->send(wp, wp, act_win_bytes);
#endif
                        } else {
                            act_receiver->receive();
                        }
                    }
                    cb_push_back(cb_act_window, act_win);
                }
                if constexpr (wgt_here) {
                    reserve_window(cb_weight_window, wgt_win, e);
                    if (e == 0 || !wgt_resident) {
                        const uint32_t wp = get_write_ptr(cb_weight_window);
                        if (wgt_send) {
                            mrs::read_wgt_window(
                                wgt,
                                en.col_off + band_j * bn,
                                mrs::band_valid(en.cols, band_j, bn),
                                blk,
                                kb,
                                Nt,
                                bn,
                                wp,
                                wgt_tile_bytes);
                            noc_async_read_barrier();
                            wgt_sender->send(wp, wp, wgt_win_bytes);
                        } else {
                            wgt_receiver->receive();
                        }
                    }
                    cb_push_back(cb_weight_window, wgt_win);
                }
                service(e, false);
            }
        }
        // Before the next entry (whose windows may block in a multicast receive): every earlier entry handed over, so
        // compute always has a free finished slot for this entry's finish.
        service(e, true);
    }
    service(num_entries, true);
    while (npend > 0) {
        pop_oldest(true);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
