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
//   store_output (the owner's last piece): the valid rows x cols of the finished slot to the output tensor(s), split by
//     column into the two outputs of a split call;
//   hand_to_port (a chain start or relay): increment this core's own hand-off flag on the port (one word per (half,
//     core of the link group), Perf 1) as soon as the slot is finished, so the port can pull it without waiting for
//     the rest of the half; the port pulls the slot and acks on this core's consumed counter of that direction, and
//     only then is the slot popped (FIFO order).
//
// Raw-API note: the handoff (remote semaphore increment, consumed ack) has no helper; the multicast uses the
// kernel_lib Mcast helper, except the resident operand's first pass under RSF_GATHER (Perf 1, latency bucket: raw
// gather into the line's last core + raw multicast; the helper cannot gather from several senders; measured
// glm53_q_a_proj_rows 45.6 -> 41.0 us whole op, see the block below); the output writes are plain TensorAccessor page
// writes.

#include <cstdint>
#include <type_traits>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/latency/kernels/matmul_reduce_scatter_common.hpp"
using namespace dataflow_kernel_lib;

#ifndef RSF_GATHER
#define RSF_GATHER 0
#define RSF_N 1
#define RSF_FLAG0 0
#define RSF_LANDED 0
#define RSF_INFLIGHT 2
#endif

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
    constexpr uint32_t NMAXL = get_compile_time_arg_val(20);  // hand-off flag words per half on a port
    constexpr auto act_args = TensorAccessorArgs<21>();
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
    const uint32_t cl = get_arg_val<uint32_t>(6);          // index in this core's link group
    const uint32_t flags_addr = get_arg_val<uint32_t>(7);  // the ports' hand-off flags (same address on every core)

    const auto act = TensorAccessor(act_args, act_addr, act_tile_bytes);
    const auto wgt = TensorAccessor(wgt_args, wgt_addr, wgt_tile_bytes);
    const auto out_lo = TensorAccessor(out_lo_args, out_lo_addr, out_tile_bytes);
    const auto out_hi = TensorAccessor(out_hi_args, out_hi_addr, out_tile_bytes);

    // this core's hand-off flag on its ports, this core's consumed acks (program semaphores 0 / 1 = directions E / W)
    const uint32_t handoff_flag = flags_addr + 4 * (half * NMAXL + cl);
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
        const uint32_t row_off = w0 & 0xFFFF, col_off = w0 >> 16;
        const uint32_t rows = w1 & 0xFFFF, cols = w1 >> 16;
        const uint32_t r_lo = band_i * bm, c_lo = band_j * bn;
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
                // One handoff per direction outstanding: the next piece is handed to a port only after it consumed
                // the previous one (kept from the shared-counter hand-off; with per-core flags it only paces the core).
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
                {
                    MaybeDeviceZoneScope("WR-HANDOFF");
                    noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, handoff_flag), 1);
                }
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

    // ---- resident gather (Perf 1 latency bucket, resident_split_feed experiment), RSF_GATHER ----
    // The resident operand's first pass split over its multicast line: every core reads its chunk of each window
    // (line positions < RSF_NC_READ on the reader kernel, NCRISC / NoC0; the others here, NoC1, RSF_INFLIGHT windows
    // ahead); the reader kernels of all but the line's last core write their chunk to the last core (NoC0, toward it:
    // no wrap) followed by a flag per sender; the last core multicasts each whole window to the others on NoC1 from the
    // line's high end (NoC1 travels toward lower coordinates: no torus wrap), followed by its own flag. Measured
    // (fastest chip): glm53_q_a_proj_rows 45.6 -> 41.0 us, kimi_k31_q_a_proj_rows 40.7 -> 37.1, glm53_qkv_a_rows 58.2
    // -> 54.2, kimi_k31_qkv_a_rows 53.6 -> 49.9 (the first pass was bound by 16 senders' reads plus a wrapping NoC1
    // multicast). Raw-API note: bypasses the kernel_lib Mcast helper for the first pass (a gather into the line's last
    // core with a monotone flag per sender; the helper has one data-ready cell per channel, a fixed or rotating sender
    // and no gather).
    constexpr bool res_act = act_here && act_resident;
    constexpr bool res_wgt = wgt_here && wgt_resident;
    constexpr bool rsf_res = res_act || res_wgt;
    constexpr bool rsf_gather = rsf_res && RSF_GATHER != 0;
    const uint32_t act_base0 = get_write_ptr(cb_act_window);  // the CBs' starts (nothing reserved yet)
    const uint32_t wgt_base0 = get_write_ptr(cb_weight_window);

    auto rsf_gather_pass = [&](const mrs::Entry& en, const auto& acc) {
        using Acc = std::decay_t<decltype(acc)>;
        constexpr bool IS_W = res_wgt;
        constexpr uint32_t n = RSF_N;
        constexpr uint32_t bw = IS_W ? bn : bm;
        constexpr uint32_t win = IS_W ? wgt_win : act_win;
        constexpr uint32_t tb = IS_W ? wgt_tile_bytes : act_tile_bytes;
        constexpr uint32_t wb = win * tb;
        constexpr uint32_t cb = IS_W ? cb_weight_window : cb_act_window;
        const uint32_t base = IS_W ? wgt_base0 : act_base0;
        const uint32_t pos = get_arg_val<uint32_t>(8);
        const uint32_t band0 = IS_W ? en.col_off + band_j * bn : en.row_off + band_i * bm;
        const uint32_t nvalid = IS_W ? mrs::band_valid(en.cols, band_j, bn) : mrs::band_valid(en.rows, band_i, bm);
        const bool i_read = pos >= get_arg_val<uint32_t>(11);  // positions < nc read on the reader kernel
        rsf::ChunkReader<IS_W, kb, bw, Kt, Nt, nkb, win, RSF_INFLIGHT, Acc> rr{
            acc, band0, nvalid, base, tb, rsf::chunk_lo(win, n, pos), rsf::chunk_hi(win, n, pos)};
        volatile tt_l1_ptr uint32_t* landed_ptr =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RSF_LANDED));
        if (i_read) {
            rr.issue_more();
        }
        if (pos == n - 1) {
            const uint32_t rs = get_arg_val<uint32_t>(9), re = get_arg_val<uint32_t>(10);
            const uint32_t sx = rs & 0xFFFF, sy = rs >> 16, ex = re & 0xFFFF, ey = re >> 16;
            const uint32_t my_flag = get_semaphore(RSF_FLAG0 + n - 1);
            volatile tt_l1_ptr uint32_t* my_flag_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(my_flag);
            for (uint32_t w = 0; w < nkb; ++w) {
                reserve_window(cb, win, 0);
                if (i_read) {
                    rr.wait(w);
                } else {
                    noc_semaphore_wait_min(landed_ptr, w + 1);
                }
                for (uint32_t k = 0; k + 1 < n; ++k) {
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RSF_FLAG0 + k)), w + 1);
                }
                if constexpr (n > 1) {
                    const uint32_t a = base + w * wb;
                    noc_async_write_multicast(a, get_noc_multicast_addr(sx, sy, ex, ey, a), wb, n - 1, true);
                    noc_async_writes_flushed();  // the data (and the previous flag) left L1
                    *my_flag_ptr = w + 1;
                    noc_semaphore_set_multicast(my_flag, get_noc_multicast_addr(sx, sy, ex, ey, my_flag), n - 1);
                }
                cb_push_back(cb, win);
            }
        } else {
            volatile tt_l1_ptr uint32_t* last_flag =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RSF_FLAG0 + n - 1));
            for (uint32_t w = 0; w < nkb; ++w) {
                reserve_window(cb, win, 0);
                while (true) {
                    if (i_read) {  // publish this core's landed chunks for the reader kernel's forward
                        rr.poll();
                        if (*landed_ptr != rr.landed) {
                            *landed_ptr = rr.landed;
                        }
                    }
                    invalidate_l1_cache();
                    if (*last_flag > w) {
                        break;
                    }
                }
                cb_push_back(cb, win);
            }
        }
        if (i_read) {
            rr.wait(nkb - 1);
            *landed_ptr = rr.landed;
            noc_async_read_set_trid(0);
        }
    };

    for (uint32_t e = 0; e < num_entries; ++e) {
        const mrs::Entry en = mrs::entry(table_base, half, num_entries, e);
        if constexpr (act_here || wgt_here) {
            MaybeDeviceZoneScope("WR-RESIDENT");
            bool gathered = false;
            if constexpr (rsf_gather) {
                if (e == 0) {
                    if constexpr (res_wgt) {
                        rsf_gather_pass(en, wgt);
                    } else {
                        rsf_gather_pass(en, act);
                    }
                    gathered = true;
                }
            }
            for (uint32_t blk = 0; blk < nkb && !gathered; ++blk) {
                if constexpr (act_here) {
                    reserve_window(cb_act_window, act_win, e);
                    if (e == 0 || !act_resident) {
                        const uint32_t wp = get_write_ptr(cb_act_window);
                        if (act_send) {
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
