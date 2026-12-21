// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): the resident operand, the outputs and the port hand-over.
//
// mcast_resident_kblocks: the operand every piece of a half shares (A for scatter -1, W for -2) when it fits L1: the
//   first entry reads and multicasts it window by window (kernel_lib Mcast channel); later entries re-push the same
//   windows without data (the CB holds exactly one panel, so the FIFO revisits the same addresses). The streamed
//   operand is the reader's (NCRISC, NoC0). Resident W (wgt_fill, compute bucket Perf 1, round 2): the sender's DRAM
//   reads of the first entry are split by K-rows over both RISCs and both NoCs (bucket compute, round 4,
//   perf_experiments/fill_split_noc): the reader reads K-rows [0, kb/2) of each window (NoC0, one window ahead) and
//   hands them over on the L1 counter fill_sem; this kernel reads K-rows [kb/2, kb) (NoC1, one window ahead: window
//   blk + 1's reads are issued before window blk's multicast), waits for its own reads and the reader's part, and
//   multicasts the whole window (NoC1). The W senders sit at their line's last index, the NoC1 multicast's start
//   corner, so the multicast runs straight along the line instead of around the row ring (descriptor). Measured
//   (whole op, same session, fastest / slowest chip): mimo_v26_flash_o_proj -6.7 / -7.1%, mimo_v26_flash_mlp_down
//   -4.1 / -7.5%; the reads on the reader alone with staggered senders (the previous path) were NoC0-bound, the same
//   split with staggered senders was NoC1-bound (the multicasts wrap the row ring and share it with the reads).
//   Resident A (scatter -1) needs no change here: its line spans both
//   halves on the host (one sender reads each A window once per chip). Carve-out (Perf 1, measured): when neither
//   operand fits resident, A stays here as a streamed operand (read every entry, NoC1) and only W goes to the reader:
//   both streams on one RISC were 25% slower on kimi_k3_dense_ffn_down_packed4. The first grp entries, K-interleaved on
//   compute (mrs::window_of; Perf 1 of bucket compute, round 3), share the first pass: entries 1 .. grp-1 push nothing.
// Between windows, and blocking at the end of each entry:
//   store_output (the owner's last piece): the valid rows x cols of the finished slot to the output tensor(s), split by
//     column into the two outputs of a split call;
//   hand_to_port (a chain start or relay): increment the port's handoff counter of this core's half as soon as the
//     slot is finished; the port pulls the slot and acks on this core's consumed counter of that direction, and only
//     then is the slot popped (FIFO order).
//
// Raw-API note: the handoff (remote semaphore increment, consumed ack) has no helper; the multicast uses the
// kernel_lib Mcast helper; the output writes are plain TensorAccessor page writes.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/compute/kernels/matmul_reduce_scatter_common.hpp"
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
    constexpr bool wgt_fill = get_compile_time_arg_val(20) != 0;  // resident W: first-entry reads split with the reader
    constexpr uint32_t fill_sem = get_compile_time_arg_val(21);
    // entries 0 .. grp-1 are K-interleaved on compute and share ONE pass over the resident panel (entry 0's, with the
    // data); entries >= grp re-push it as before
    constexpr uint32_t grp = get_compile_time_arg_val(22);
    static_assert(grp == 1 || act_resident || wgt_resident, "a group needs a resident operand");
    // W is on this kernel only as the resident W, and its first-pass DRAM reads are then split with the reader
    // (wgt_fill)
    static_assert(!wgt_here || (wgt_resident && wgt_fill), "W on the writer = resident W with the split fill");
    constexpr auto act_args = TensorAccessorArgs<23>();
    constexpr auto wgt_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto out_lo_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto out_hi_args = TensorAccessorArgs<out_lo_args.next_compile_time_args_offset()>();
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
    const uint32_t gm = get_arg_val<uint32_t>(6);  // grid lines of the M / N bands (band shifts wrap at them)
    const uint32_t gn = get_arg_val<uint32_t>(7);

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

    volatile tt_l1_ptr uint32_t* fill_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(fill_sem));
    // wgt_fill: this kernel's part of first-pass window b (K-rows [kb/2, kb)), straight into its empty panel slot
    const uint32_t wgt_base = get_write_ptr(cb_weight_window);
    auto fill_part = [&](uint32_t b) {
        const mrs::Entry en0 = mrs::entry(table_base, half, num_entries, 0);  // every piece of a half: the same columns
        const uint32_t bj = mrs::rot_band(band_j, en0.shift_n, gn);
        mrs::read_wgt_part<kb / 2, kb>(
            wgt,
            en0.col_off + bj * bn,
            mrs::band_valid(en0.cols, bj, bn),
            b,
            kb,
            Nt,
            bn,
            wgt_base + b * wgt_win_bytes,
            wgt_tile_bytes);
    };
    const uint32_t entry0 = table_base + half * num_entries * 3;
    // Slots handed to a port and not yet popped, oldest first (at most the handoff depth).
    uint32_t pend_dir[handoff_depth];
    uint32_t pend_need[handoff_depth];
    uint32_t pend_head = 0, npend = 0;
    uint32_t handed[2] = {0, 0};
    uint32_t next_out = 0;  // the next entry whose finished slot is to be stored / handed over

    auto store_final = [&](uint32_t e) {
        MaybeDeviceZoneScope("WR-OUTPUT");
        const uint32_t w0 = get_common_arg_val<uint32_t>(entry0 + 3 * e);
        const uint32_t w1 = get_common_arg_val<uint32_t>(entry0 + 3 * e + 1);
        const uint32_t w2 = get_common_arg_val<uint32_t>(entry0 + 3 * e + 2);
        const uint32_t row_off = w0 & 0xFFFF, col_off = w0 >> 16;
        const uint32_t rows = w1 & 0xFFFF, cols = w1 >> 16;
        const uint32_t r_lo = mrs::rot_band(band_i, (w2 >> 20) & 0x3F, gm) * bm;
        const uint32_t c_lo = mrs::rot_band(band_j, w2 >> 26, gn) * bn;
        const uint32_t vr = rows > r_lo ? ((rows - r_lo) < bm ? (rows - r_lo) : bm) : 0;
        const uint32_t vc = cols > c_lo ? ((cols - c_lo) < bn ? (cols - c_lo) : bn) : 0;
        const uint32_t rptr = get_read_ptr(cb_finished);
        for (uint32_t r = 0; r < vr; ++r) {
            const uint32_t orow = row_off + r_lo + r - block_row0;
            for (uint32_t c = 0; c < vc; ++c) {
                const uint32_t ocol = col_off + c_lo + c - block_col0;
                const uint32_t src = rptr + (r * bn + c) * out_tile_bytes;
                if (ocol < split_width) {
                    noc_async_write_page(orow * split_width + ocol, out_lo, src);
                } else {
                    noc_async_write_page(orow * hi_width + (ocol - split_width), out_hi, src);
                }
            }
        }
        noc_async_write_barrier();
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
                cb_wait_front(cb_finished, P);
                store_final(next_out);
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
        if ((act_here || wgt_here) && (e == 0 || e >= grp)) {
            MaybeDeviceZoneScope("WR-RESIDENT");
            for (uint32_t blk = 0; blk < nkb; ++blk) {
                if constexpr (act_here) {
                    reserve_window(cb_act_window, act_win, e);
                    if (e == 0 || !act_resident) {
                        const uint32_t wp = get_write_ptr(cb_act_window);
                        if (act_send) {
                            const uint32_t bi = mrs::rot_band(band_i, en.shift_m, gm);
                            mrs::read_act_window(
                                act,
                                en.row_off + bi * bm,
                                mrs::band_valid(en.rows, bi, bm),
                                blk,
                                kb,
                                Kt,
                                wp,
                                act_tile_bytes);
                            noc_async_read_barrier();
                            act_sender->send(wp, wp, MRS_MCAST_BYTES(act_win_bytes));
                        } else {
                            act_receiver->receive();
                        }
                    }
                    cb_push_back(cb_act_window, act_win);
                }
                if constexpr (wgt_here) {
                    reserve_window(cb_weight_window, wgt_win, e);
                    if (e == 0) {  // resident: later entries re-push the panel without data
                        const uint32_t wp = get_write_ptr(cb_weight_window);
                        if (wgt_send) {
                            if (blk == 0) {
                                fill_part(0);
                            }
                            {
                                MaybeDeviceZoneScope("WR-FILL-RD");
                                noc_async_read_barrier();  // this kernel's part of window blk landed (its only reads)
                            }
                            {
                                MaybeDeviceZoneScope("WR-FILL-WAIT");
                                noc_semaphore_wait_min(fill_cnt, blk + 1);  // the reader landed its part of blk
                            }
                            if (blk == nkb - 1) {
                                *fill_cnt = 0;  // the reader's last signal of this call was seen: re-arm
                            } else {
                                fill_part(blk + 1);  // read-ahead: window blk + 1's reads under blk's multicast
                            }
                            wgt_sender->send(wp, wp, MRS_MCAST_BYTES(wgt_win_bytes));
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
