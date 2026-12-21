// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): the streamed operand(s) and the arrivals.
//
// mcast_kblocks (every operand re-read per piece: W for scatter -1, A for -2, both when neither fits L1 resident;
// the resident operand is the writer's): window by window over the whole call. Each window is split over S senders
// of its multicast line (S = 2 when the line has 2 cores and the window 2 parts; Perf 1 of the compute bucket,
// perf_experiments/feed_pipeline: deepseek_v3_o_proj -3.1%, kimi_k3_dense_ffn_down_ring -1.1%, packed4 -1.4%, flat
// elsewhere): sender s (line index s L / S) reads part s of its band from DRAM on NoC0 and multicasts it along the
// line (one kernel_lib Mcast channel per part); every core takes the parts in channel order (mrs::exchange_window).
// Read-ahead (Perf 1): a sender issues the next window's DRAM reads before multicasting the current one, so the reads
// overlap the multicast (the CB holds 3 windows). Windows come in the call's window order (mrs::window_of: the first
// grp entries K-interleaved, Perf 1 of bucket compute, round 3). NoC0 because the reads of a row-0 sender on NoC1 are
// link-bound (Perf 1 bench: 3x the time).
// wgt_fill (scatter -2, W resident on the writer; compute bucket Perf 1, round 2, perf_experiments/resident_fill): on
// the cores that send the writer's W multicast (fill_send), K-rows [0, kb/2) of each first-entry W window are read
// here, on NoC0, one window ahead with the streamed operand's windows, straight into the free panel slots (the panel
// is empty in the first entry), and each landed part is handed to the writer by an L1 counter (semaphore fill_sem);
// the writer reads K-rows [kb/2, kb) itself on NoC1 and multicasts the whole window on NoC1 (bucket compute, round 4,
// perf_experiments/fill_split_noc: the first pass's reads on both NoCs).
// read_arrival, as early as possible: between windows (non-blocking) and, at the end of each entry (of the group of
// K-interleaved entries: after its last window), blocking, so the next entry's windows never wait behind an arrival
// compute still needs. An arrival: wait the global arrival
// counter of that direction, then read the P-tile landing page into cb_arrival_{e,w}. At the end every arrival
// counter is decremented by what this call consumed (back to 0 for the next call).
//
// Raw-API note: the arrival wait and the landing-page read have no helper (a counter-gated single read of a page the
// fabric wrote); the operand multicast uses the kernel_lib Mcast helper.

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
    constexpr uint32_t cb_arrival_e = get_compile_time_arg_val(2);
    constexpr uint32_t cb_arrival_w = get_compile_time_arg_val(3);
    constexpr uint32_t Kt = get_compile_time_arg_val(4);
    constexpr uint32_t Nt = get_compile_time_arg_val(5);
    constexpr uint32_t kb = get_compile_time_arg_val(6);
    constexpr uint32_t nkb = get_compile_time_arg_val(7);
    constexpr uint32_t bm = get_compile_time_arg_val(8);
    constexpr uint32_t bn = get_compile_time_arg_val(9);
    constexpr uint32_t P = get_compile_time_arg_val(10);
    constexpr uint32_t num_entries = get_compile_time_arg_val(11);
    constexpr bool act_here = get_compile_time_arg_val(12) != 0;  // A streamed (this kernel's)
    constexpr bool wgt_here = get_compile_time_arg_val(13) != 0;  // W streamed (this kernel's)
    constexpr uint32_t act_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t wgt_tile_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t cores_per_half = get_compile_time_arg_val(16);
    constexpr uint32_t act_depth = get_compile_time_arg_val(17);  // windows in cb_act_window
    constexpr uint32_t wgt_depth = get_compile_time_arg_val(18);
    constexpr uint32_t act_S = get_compile_time_arg_val(19);  // senders per A line (1 or 2)
    constexpr uint32_t wgt_S = get_compile_time_arg_val(20);  // senders per W line (1 or 2)
    constexpr bool wgt_fill = get_compile_time_arg_val(21) != 0;  // resident W: first-entry reads are this kernel's
    constexpr uint32_t fill_sem = get_compile_time_arg_val(22);
    constexpr uint32_t grp = get_compile_time_arg_val(23);  // entries K-interleaved at the start (mrs::window_of)
    constexpr auto act_args = TensorAccessorArgs<24>();
    constexpr auto wgt_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto landing_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto mc_act =
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    constexpr auto mc_wgt =
        McastArgs<get_named_compile_time_arg_val("wgt_ct_offset"), get_named_compile_time_arg_val("wgt_rt_offset")>();
    constexpr auto mc_act1 =
        McastArgs<get_named_compile_time_arg_val("act1_ct_offset"), get_named_compile_time_arg_val("act1_rt_offset")>();
    constexpr auto mc_wgt1 =
        McastArgs<get_named_compile_time_arg_val("wgt1_ct_offset"), get_named_compile_time_arg_val("wgt1_rt_offset")>();
    static_assert(act_S >= 1 && act_S <= 2 && wgt_S >= 1 && wgt_S <= 2, "one or two senders per line");

    constexpr uint32_t act_win = bm * kb, wgt_win = kb * bn;
    constexpr uint32_t act_win_bytes = act_win * act_tile_bytes, wgt_win_bytes = wgt_win * wgt_tile_bytes;
    // the window parts (part 1 = part 0 when S = 1) and part 0's bytes (part 1 lands right after it)
    constexpr mrs::Part ap0 = mrs::act_part(bm, kb, 0, act_S), ap1 = mrs::act_part(bm, kb, act_S - 1, act_S);
    constexpr mrs::Part wp0 = mrs::wgt_part(kb, 0, wgt_S), wp1 = mrs::wgt_part(kb, wgt_S - 1, wgt_S);
    constexpr uint32_t act_b0 = mrs::act_part0_bytes(bm, kb, act_S, act_tile_bytes);
    // A streamed W window of a short band (ncols < bn valid columns) is packed at its valid width (k * ncols + c) and
    // multicast at that size: the multicast payload follows the valid tiles like the reads and the compute (whose
    // short path then strides in1 by ncols). Measured (perf_experiments/rotate_remainder, rotated bands):
    // deepseek_v3_o_proj -0.7% over the bn-wide window, flat on kimi_k3_kda_o_proj_ring and
    // kimi_k3_dense_ffn_down_ring.
    auto wgt_stride = [](uint32_t ncols) -> uint32_t { return ncols >= bn ? bn : (ncols ? ncols : 1); };
    constexpr uint32_t landing_page_bytes = P * 2048;
    constexpr uint32_t table_base = 5;

    const uint32_t act_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wgt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t landing_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t arrival_sem_addr[2] = {get_common_arg_val<uint32_t>(3), get_common_arg_val<uint32_t>(4)};

    const uint32_t half = get_arg_val<uint32_t>(0);
    const uint32_t band_i = get_arg_val<uint32_t>(1);
    const uint32_t band_j = get_arg_val<uint32_t>(2);
    const uint32_t core_in_half = get_arg_val<uint32_t>(3);
    const bool fill_send = wgt_fill && get_arg_val<uint32_t>(4) != 0;  // this core sends the writer's W multicast
    const uint32_t gm = get_arg_val<uint32_t>(5);  // grid lines of the M / N bands (band shifts wrap at them)
    const uint32_t gn = get_arg_val<uint32_t>(6);

    const auto act = TensorAccessor(act_args, act_addr, act_tile_bytes);
    const auto wgt = TensorAccessor(wgt_args, wgt_addr, wgt_tile_bytes);
    const auto landing = TensorAccessor(landing_args, landing_addr, landing_page_bytes);
    const uint32_t cb_arrival[2] = {cb_arrival_e, cb_arrival_w};

    Noc noc;
    auto act_sender = mc_act.optional_sender(noc);
    auto act_receiver = mc_act.optional_receiver(noc);
    auto wgt_sender = mc_wgt.optional_sender(noc);
    auto wgt_receiver = mc_wgt.optional_receiver(noc);
    auto act_sender1 = mc_act1.optional_sender(noc);
    auto act_receiver1 = mc_act1.optional_receiver(noc);
    auto wgt_sender1 = mc_wgt1.optional_sender(noc);
    auto wgt_receiver1 = mc_wgt1.optional_receiver(noc);
    const bool act_send0 = act_here && mc_act.can_send();
    const bool wgt_send0 = wgt_here && mc_wgt.can_send();
    const bool act_send1 = act_here && act_S > 1 && mc_act1.can_send();
    const bool wgt_send1 = wgt_here && wgt_S > 1 && mc_wgt1.can_send();
    const bool act_send = act_send0 || act_send1;
    const bool wgt_send = wgt_send0 || wgt_send1;
    // wgt_fill: the first pass's W K-block of window w (its entry 0 window: entry 0 is the first to use each K-block,
    // grouped or not) is read here, into panel slot blk, and signalled on fill_cnt
    auto fill_reads = [&](uint32_t w) __attribute__((always_inline)) -> bool {
        return fill_send && mrs::window_of(w, nkb, grp).e == 0;
    };
    auto has_reads = [&](uint32_t w)
                         __attribute__((always_inline)) -> bool { return act_send || wgt_send || fill_reads(w); };
    volatile tt_l1_ptr uint32_t* fill_cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(fill_sem));
    // CB starts (the write pointers before any push) for the read-ahead's wrapped addresses
    const uint32_t act_base = get_write_ptr(cb_act_window);
    const uint32_t wgt_base = get_write_ptr(cb_weight_window);

    // ---- read_arrival ----
    uint32_t arrivals[2] = {0, 0};
    volatile tt_l1_ptr uint32_t* counter[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_sem_addr[0]),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_sem_addr[1])};
    uint32_t next_arr = 0;
    uint32_t done_mask = 0;
    auto service_arrivals = [&](uint32_t limit, bool block) {
        while (next_arr < limit) {
            const mrs::Entry en = mrs::entry(table_base, half, num_entries, next_arr);
            for (uint32_t d = 0; d < 2; ++d) {
                if (!((en.arr_mask >> d) & 1) || ((done_mask >> d) & 1)) {
                    continue;
                }
                if (!block) {
                    invalidate_l1_cache();
                    if (*counter[d] < arrivals[d] + 1 || !cb_pages_reservable_at_back(cb_arrival[d], P)) {
                        return;
                    }
                } else {
                    MaybeDeviceZoneScope("RD-ARR-WAIT");
                    noc_semaphore_wait_min(counter[d], arrivals[d] + 1);
                }
                ++arrivals[d];
                cb_reserve_back(cb_arrival[d], P);
                const uint32_t page = (en.gid * 2 + d) * cores_per_half + core_in_half;
#if !defined(MRS_ABL_NOXPORT)
                noc_async_read(landing.get_noc_addr(page), get_write_ptr(cb_arrival[d]), landing_page_bytes);
#else
                (void)page;
#endif
                noc_async_read_barrier();
                cb_push_back(cb_arrival[d], P);
                done_mask |= 1u << d;
            }
            done_mask = 0;
            ++next_arr;
        }
    };

    // ---- mcast_kblocks (streamed operands), with read-ahead on the senders ----
    // issue the DRAM reads of this sender's part of window w into (l1_act, l1_wgt)
    auto issue = [&](uint32_t w, uint32_t l1_act, uint32_t l1_wgt) {
        const mrs::Win wn = mrs::window_of(w, nkb, grp);
        const uint32_t e = wn.e, blk = wn.blk;
        const mrs::Entry en = mrs::entry(table_base, half, num_entries, e);
        const uint32_t bi = mrs::rot_band(band_i, en.shift_m, gm), bj = mrs::rot_band(band_j, en.shift_n, gn);
        if (act_send) {
            const uint32_t row0 = en.row_off + bi * bm, nrows = mrs::band_valid(en.rows, bi, bm);
            if (act_send1) {
                mrs::read_act_part<ap1.r0, ap1.r1, ap1.k0, ap1.k1>(
                    act, row0, nrows, blk, kb, Kt, l1_act, act_tile_bytes);
            } else {
                mrs::read_act_part<ap0.r0, ap0.r1, ap0.k0, ap0.k1>(
                    act, row0, nrows, blk, kb, Kt, l1_act, act_tile_bytes);
            }
        }
        if constexpr (wgt_fill) {
            if (fill_reads(w)) {  // this kernel's part of the window: K-rows [0, kb/2) (the writer reads the rest)
                const uint32_t col0 = en.col_off + bj * bn, ncols = mrs::band_valid(en.cols, bj, bn);
                mrs::read_wgt_part<0, kb / 2>(
                    wgt, col0, ncols, blk, kb, Nt, bn, wgt_base + blk * wgt_win_bytes, wgt_tile_bytes);
            }
        }
        if (wgt_send) {
            const uint32_t col0 = en.col_off + bj * bn, ncols = mrs::band_valid(en.cols, bj, bn);
            const uint32_t ws = wgt_stride(ncols);
            if (wgt_send1) {
                mrs::read_wgt_part<wp1.k0, wp1.k1>(wgt, col0, ncols, blk, kb, Nt, ws, l1_wgt, wgt_tile_bytes);
            } else {
                mrs::read_wgt_part<wp0.k0, wp0.k1>(wgt, col0, ncols, blk, kb, Nt, ws, l1_wgt, wgt_tile_bytes);
            }
        }
    };
    auto next_slot = [](uint32_t wptr, uint32_t base, uint32_t win_bytes, uint32_t depth) {
        const uint32_t a = wptr + win_bytes;
        return a >= base + depth * win_bytes ? a - depth * win_bytes : a;
    };

    constexpr uint32_t total = num_entries * nkb;
    if constexpr (act_here || wgt_here) {
        if (act_send) {
            cb_reserve_back(cb_act_window, act_win);
        }
        if (wgt_send) {
            cb_reserve_back(cb_weight_window, wgt_win);
        }
        if (has_reads(0)) {
            issue(0, get_write_ptr(cb_act_window), get_write_ptr(cb_weight_window));
        }
    }
    constexpr uint32_t grouped = grp * nkb;  // windows of the K-interleaved first entries
    for (uint32_t w = 0; w < total; ++w) {
        const mrs::Win wn = mrs::window_of(w, nkb, grp);
        const uint32_t e = wn.e, blk = wn.blk;
        if constexpr (act_here || wgt_here) {
            MaybeDeviceZoneScope("RD-STREAM");
            if (has_reads(w)) {
                noc_async_read_barrier();  // window w landed (the only reads outstanding)
                if (fill_reads(w)) {
                    *fill_cnt = blk + 1;  // this kernel's part of resident W window blk is in L1
                }
            }
            // read-ahead: window w + 1 into the next slot while w multicasts. Keyed on the NEXT window's reads: a
            // W-fill sender that streams nothing reads only entry 0's windows, which a group interleaves with
            // read-free ones
            if (w + 1 < total && has_reads(w + 1)) {
                uint32_t na = 0, nw = 0;
                if (act_send) {
                    cb_reserve_back(cb_act_window, 2 * act_win);
                    na = next_slot(get_write_ptr(cb_act_window), act_base, act_win_bytes, act_depth);
                }
                if (wgt_send) {
                    cb_reserve_back(cb_weight_window, 2 * wgt_win);
                    nw = next_slot(get_write_ptr(cb_weight_window), wgt_base, wgt_win_bytes, wgt_depth);
                }
                issue(w + 1, na, nw);
            }
            if constexpr (act_here) {
                if (!act_send) {
                    cb_reserve_back(cb_act_window, act_win);
                }
                mrs::exchange_window<act_S>(
                    act_sender,
                    act_receiver,
                    act_send0,
                    act_sender1,
                    act_receiver1,
                    act_send1,
                    get_write_ptr(cb_act_window),
                    act_b0,
                    act_win_bytes - act_b0);
                cb_push_back(cb_act_window, act_win);
            }
            if constexpr (wgt_here) {
                if (!wgt_send) {
                    cb_reserve_back(cb_weight_window, wgt_win);
                }
                const mrs::Entry wen = mrs::entry(table_base, half, num_entries, e);
                const uint32_t ws = wgt_stride(mrs::band_valid(wen.cols, mrs::rot_band(band_j, wen.shift_n, gn), bn));
                const uint32_t wgt_b0 = (wp0.k1 - wp0.k0) * ws * wgt_tile_bytes;
                mrs::exchange_window<wgt_S>(
                    wgt_sender,
                    wgt_receiver,
                    wgt_send0,
                    wgt_sender1,
                    wgt_receiver1,
                    wgt_send1,
                    get_write_ptr(cb_weight_window),
                    wgt_b0,
                    kb * ws * wgt_tile_bytes - wgt_b0);
                cb_push_back(cb_weight_window, wgt_win);
            }
        }
        // the grouped entries' arrivals: polled through the group, blocking after its last window
        const uint32_t arr_limit = w < grouped ? grp : e + 1;
        service_arrivals(arr_limit, false);
        if (w < grouped ? w == grouped - 1 : blk == nkb - 1) {
            service_arrivals(arr_limit, true);
        }
    }

    // re-arm the arrival counters for the next call
    for (uint32_t d = 0; d < 2; ++d) {
        if (arrivals[d]) {
            noc_semaphore_inc(get_noc_addr(arrival_sem_addr[d]), 0u - arrivals[d]);
        }
    }
    noc_async_atomic_barrier();
}
