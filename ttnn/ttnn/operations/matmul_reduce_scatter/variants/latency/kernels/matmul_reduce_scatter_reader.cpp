// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): the streamed operand(s) and the arrivals.
//
// mcast_kblocks (every operand re-read per piece: W for scatter -1, A for -2, both when neither fits L1 resident;
// the resident operand is the writer's): window by window over the whole call, the first core of each multicast line
// reads its band of the window from DRAM on NoC0 and multicasts it along the line (kernel_lib Mcast channel); the
// others receive it. Read-ahead (Perf 1): the sender issues the next window's DRAM reads before multicasting the
// current one, so the reads overlap the multicast (the CB holds 3 windows). NoC0 because the reads of a row-0 sender
// on NoC1 are link-bound (Perf 1 bench: 3x the time).
// read_arrival, as early as possible: between windows (non-blocking) and, at the end of each entry, blocking, so the
// next entry's windows never wait behind an arrival compute still needs. An arrival travelling d lands in the receive
// ring of this chip's port (back(d), l) (Perf 1, port_chunk_cost experiment); that port increments this core's
// arrival counter of d once this core's chunk is in its ring. Then: read the P tiles from the ring slot (group base of
// the item, from the host, + this core's index in its link group / K) into cb_arrival_{e,w} and ack on the slot's word
// (the port frees the slot once every chunk of it was read). The ring's address was published by the port into the
// program semaphore sem_rxbase. Carve-out ("dram" mode: a line whose arrivals do not fit the ports' L1): the arrival
// lands in its DRAM page of (piece, direction, core) with a fused increment of this core's counter, and is read from
// there. At the end every arrival counter is decremented by what this call consumed.
//
// Whole-call slots (Perf 1 latency bucket, w_stream_twin experiment), when every window of the call fits L1: each
// window has its own slot in the streamed CB, so no slot is reused within a call and the line needs no receiver
// handshake. NREAD cores of the line read each window (the first core and the helpers, a contiguous tile range
// each); a helper writes its part into the first core's slot and counts it there; the first core, once every part
// landed, multicasts the whole window down the line (one tree from the line's start, as the base channel) followed
// by a linked flag write of its running window count; a core pushes window w once that count reaches w + 1. The
// readers run free (not paced by compute), one window's reads in flight ahead of the multicast.
//
// Raw-API note: the arrival wait and the ring read have no helper (a counter-gated single read of another core's L1
// with an ack); the base operand multicast uses the kernel_lib Mcast helper. The slots feed is raw NoC: the Mcast
// channel has a receiver handshake per window (not needed when no slot is reused, and it paced the stream) and one
// reader per line (the reads of one core bound deepseek_v3_q_a_proj's entries: 2.3 us per 45.7 KB window).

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
#define RSF_RES_W 1
#endif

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
    constexpr uint32_t RX_K = get_compile_time_arg_val(19);    // core chunks per receive-ring slot
    constexpr uint32_t RX_R = get_compile_time_arg_val(20);    // receive-ring slots
    constexpr uint32_t RX_HDR = get_compile_time_arg_val(21);  // slot-ack words ahead of the ring's data
    constexpr uint32_t sem_rxbase = get_compile_time_arg_val(22);
    constexpr bool land_dram = get_compile_time_arg_val(23) != 0;  // carve-out: arrivals in DRAM landing pages
    constexpr bool slots = get_compile_time_arg_val(24) != 0;      // whole-call slots feed of the streamed operand
    constexpr uint32_t NREAD = get_compile_time_arg_val(25);       // readers per line
    constexpr uint32_t sem_feed = get_compile_time_arg_val(26);    // window counter (+ 1: helper parts, first core)
    constexpr auto act_args = TensorAccessorArgs<27>();
    constexpr auto wgt_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr auto landing_args = TensorAccessorArgs<wgt_args.next_compile_time_args_offset()>();
    constexpr auto mc_act =
        McastArgs<get_named_compile_time_arg_val("act_ct_offset"), get_named_compile_time_arg_val("act_rt_offset")>();
    constexpr auto mc_wgt =
        McastArgs<get_named_compile_time_arg_val("wgt_ct_offset"), get_named_compile_time_arg_val("wgt_rt_offset")>();

    constexpr uint32_t act_win = bm * kb, wgt_win = kb * bn;
    constexpr uint32_t act_win_bytes = act_win * act_tile_bytes, wgt_win_bytes = wgt_win * wgt_tile_bytes;
    constexpr uint32_t chunk_bytes = P * 2048;
    constexpr uint32_t table_base = 5;

    const uint32_t act_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wgt_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t arrival_sem_addr[2] = {get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3)};
    const uint32_t landing_addr = get_common_arg_val<uint32_t>(4);

    // runtime: half, band i, band j, index in the half, index in the link group, receiving port xy per direction,
    // then per entry the group base of its arrival(s) (E | W << 16)
    const uint32_t half = get_arg_val<uint32_t>(0);
    const uint32_t band_i = get_arg_val<uint32_t>(1);
    const uint32_t band_j = get_arg_val<uint32_t>(2);
    const uint32_t core_in_half = get_arg_val<uint32_t>(3);
    const uint32_t cl = get_arg_val<uint32_t>(4);
    const uint32_t rx_port_xy[2] = {get_arg_val<uint32_t>(5), get_arg_val<uint32_t>(6)};
    constexpr uint32_t gb_base = 7;

    const auto act = TensorAccessor(act_args, act_addr, act_tile_bytes);
    const auto wgt = TensorAccessor(wgt_args, wgt_addr, wgt_tile_bytes);
    const auto landing = TensorAccessor(landing_args, landing_addr, chunk_bytes);
    const uint32_t cb_arrival[2] = {cb_arrival_e, cb_arrival_w};
    volatile tt_l1_ptr uint32_t* rxbase_word =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rxbase));

    Noc noc;
    auto act_sender = mc_act.optional_sender(noc);
    auto act_receiver = mc_act.optional_receiver(noc);
    auto wgt_sender = mc_wgt.optional_sender(noc);
    auto wgt_receiver = mc_wgt.optional_receiver(noc);
    const bool act_send = act_here && mc_act.can_send();
    const bool wgt_send = wgt_here && mc_wgt.can_send();
    // CB starts (the write pointers before any push) for the read-ahead's wrapped addresses
    const uint32_t act_base = get_write_ptr(cb_act_window);
    const uint32_t wgt_base = get_write_ptr(cb_weight_window);

#ifdef MRS_IDENT_CB
    // dest_finish: one bf16 identity tile for compute's in-DEST arrival add (DEST += I x arrival); zeroed by local NoC
    // reads of the core's zero region, then the diagonal (faces 0 and 3) set to 1.0. Never popped.
    {
        cb_reserve_back(MRS_IDENT_CB, 1);
        const uint32_t ia = get_write_ptr(MRS_IDENT_CB);
        const uint64_t zeros = get_noc_addr(MEM_ZEROS_BASE);
        for (uint32_t o = 0; o < 2048; o += MEM_ZEROS_SIZE) {
            noc_async_read(zeros, ia + o, MEM_ZEROS_SIZE);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ia);
        for (uint32_t i = 0; i < 16; ++i) {
            t[i * 17] = 0x3F80;
            t[768 + i * 17] = 0x3F80;
        }
        cb_push_back(MRS_IDENT_CB, 1);
    }
#endif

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
                {
                    MaybeDeviceZoneScope("RD-ARR-READ");
                    cb_reserve_back(cb_arrival[d], P);
                    if constexpr (RSF_GATHER != 0) {
                        noc_async_read_set_trid(0);
                    }
                    if constexpr (land_dram) {
                        const uint32_t page = (en.gid * 2 + d) * cores_per_half + core_in_half;
                        noc_async_read(landing.get_noc_addr(page), get_write_ptr(cb_arrival[d]), chunk_bytes);
                        noc_async_read_barrier();
                    } else {
                        invalidate_l1_cache();
                        const uint32_t rx_base = *rxbase_word;  // published before this core's first notification
                        const uint32_t gb = (get_arg_val<uint32_t>(gb_base + next_arr) >> (16 * d)) & 0xFFFF;
                        const uint32_t slot = (gb + cl / RX_K) % RX_R;
                        const uint32_t src = rx_base + RX_HDR + slot * (RX_K * chunk_bytes) + (cl % RX_K) * chunk_bytes;
                        const uint32_t px = rx_port_xy[d] & 0xFFFF, py = rx_port_xy[d] >> 16;
                        noc_async_read(get_noc_addr(px, py, src), get_write_ptr(cb_arrival[d]), chunk_bytes);
                        noc_async_read_barrier();
                        noc_semaphore_inc(get_noc_addr(px, py, rx_base + 4 * slot), 1);  // this chunk was read
                    }
                    cb_push_back(cb_arrival[d], P);
                }
                done_mask |= 1u << d;
            }
            done_mask = 0;
            ++next_arr;
        }
    };

    // ---- mcast_kblocks (streamed operands), with read-ahead on the senders ----
    // issue window w's DRAM reads into (l1_act, l1_wgt)
    constexpr uint32_t STR_TRID0 = 12;  // gather mode: streamed windows on transaction ids 12 / 13
    auto issue = [&](uint32_t w, uint32_t l1_act, uint32_t l1_wgt) {
        const uint32_t e = w / nkb, blk = w % nkb;
        if constexpr (RSF_GATHER != 0) {
            noc_async_read_set_trid(STR_TRID0 + (w & 1));
        }
        const mrs::Entry en = mrs::entry(table_base, half, num_entries, e);
        if (act_send) {
            mrs::read_act_window(
                act,
                en.row_off + band_i * bm,
                mrs::band_valid(en.rows, band_i, bm),
                blk,
                kb,
                Kt,
                l1_act,
                act_tile_bytes);
        }
        if (wgt_send) {
            mrs::read_wgt_window(
                wgt,
                en.col_off + band_j * bn,
                mrs::band_valid(en.cols, band_j, bn),
                blk,
                kb,
                Nt,
                bn,
                l1_wgt,
                wgt_tile_bytes);
        }
    };
    auto next_slot = [](uint32_t wptr, uint32_t base, uint32_t win_bytes, uint32_t depth) {
        const uint32_t a = wptr + win_bytes;
        return a >= base + depth * win_bytes ? a - depth * win_bytes : a;
    };

    constexpr uint32_t total = num_entries * nkb;

    // ---- resident gather (Perf 1 latency bucket, resident_split_feed experiment), RSF_GATHER: this core's part of the
    // resident operand's first pass ----
    // Positions < RSF_NC of the multicast line read their chunk of each resident window here (NoC0, RSF_INFLIGHT
    // windows ahead, one transaction id per window); every position but the line's last writes its chunk to the last
    // core (NoC0 unicast toward it) followed by its flag (window + 1); a chunk read by the writer (BRISC) is forwarded
    // once the writer published it in the local `landed` semaphore. Deadlock guard: a streamed step w can block until
    // the compute consumed window w - 2, which needs every line peer's chunk of resident window w - 2 at the last core,
    // so every core forwards window w - 2 before its step w (induction over the lowest blocked step). Raw-API note: no
    // helper gathers chunks into one core with a flag per sender.
    const uint32_t rsf_args = gb_base + num_entries + 4;  // after the slots feed words
    constexpr bool RES_W = RSF_RES_W != 0;
    constexpr uint32_t rsf_n = RSF_N;
    constexpr uint32_t rsf_bw = RES_W ? bn : bm;
    constexpr uint32_t rsf_win = RES_W ? wgt_win : act_win;
    constexpr uint32_t rsf_tb = RES_W ? wgt_tile_bytes : act_tile_bytes;
    constexpr uint32_t rsf_wb = rsf_win * rsf_tb;
    const uint32_t rsf_pos = RSF_GATHER != 0 ? get_arg_val<uint32_t>(rsf_args) : 0;
    const uint32_t rsf_last = RSF_GATHER != 0 ? get_arg_val<uint32_t>(rsf_args + 1) : 0;
    const bool rsf_reads = RSF_GATHER != 0 && rsf_pos < get_arg_val<uint32_t>(rsf_args + 2);
    const bool rsf_fwd = RSF_GATHER != 0 && rsf_pos + 1 < rsf_n;
    const uint32_t rsf_base = RES_W ? wgt_base : act_base;
    const mrs::Entry rsf_en = mrs::entry(table_base, half, num_entries, 0);
    const uint32_t rsf_band0 = RES_W ? rsf_en.col_off + band_j * bn : rsf_en.row_off + band_i * bm;
    const uint32_t rsf_nvalid =
        RES_W ? mrs::band_valid(rsf_en.cols, band_j, bn) : mrs::band_valid(rsf_en.rows, band_i, bm);
    const uint32_t rsf_lo = rsf::chunk_lo(rsf_win, rsf_n, rsf_pos), rsf_hi = rsf::chunk_hi(rsf_win, rsf_n, rsf_pos);
    using RsfAcc = std::conditional_t<RES_W, std::decay_t<decltype(wgt)>, std::decay_t<decltype(act)>>;
    const RsfAcc& rsf_acc = *[&]() -> const RsfAcc* {
        if constexpr (RES_W) {
            return &wgt;
        } else {
            return &act;
        }
    }();
    rsf::ChunkReader<RES_W, kb, rsf_bw, Kt, Nt, nkb, rsf_win, RSF_INFLIGHT, RsfAcc> rsf_rr{
        rsf_acc, rsf_band0, rsf_nvalid, rsf_base, rsf_tb, rsf_lo, rsf_hi};
    volatile tt_l1_ptr uint32_t* rsf_landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(RSF_LANDED));
    const uint32_t rsf_flag_src = get_semaphore(RSF_FLAG0 + (rsf_pos < 16 ? rsf_pos : 0));  // this position's flag cell
    uint32_t rsf_sent = 0;  // windows forwarded to the last core
    auto rsf_forward = [&](uint32_t w) {
        const uint32_t lx = rsf_last & 0xFFFF, ly = rsf_last >> 16;
        if (rsf_hi > rsf_lo) {
            const uint32_t a = rsf_base + w * rsf_wb + rsf_lo * rsf_tb;
            noc_async_write(a, get_noc_addr(lx, ly, a), (rsf_hi - rsf_lo) * rsf_tb);
        }
        noc_async_writes_flushed();  // the chunk (and the previous flag) left L1: same VC, lands before the flag
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rsf_flag_src) = w + 1;
        noc_semaphore_set_remote(rsf_flag_src, get_noc_addr(lx, ly, rsf_flag_src));
    };
    auto rsf_landed_count = [&]() -> uint32_t {
        if (rsf_reads) {
            return rsf_rr.landed;
        }
        invalidate_l1_cache();
        return *rsf_landed;
    };
    // forward (or, on a last core reading here, publish) every landed window; first block until `upto` windows are
    // forwarded / published
    auto rsf_pump = [&](uint32_t upto) {
        if constexpr (RSF_GATHER != 0) {
            if (rsf_reads) {
                rsf_rr.poll();
            }
            if (rsf_fwd) {
                while (rsf_sent < upto) {
                    if (rsf_reads) {
                        rsf_rr.wait(rsf_sent);
                    } else {
                        noc_semaphore_wait_min(rsf_landed, rsf_sent + 1);
                    }
                    rsf_forward(rsf_sent++);
                }
                while (rsf_sent < nkb && rsf_landed_count() > rsf_sent) {
                    rsf_forward(rsf_sent++);
                }
            } else if (rsf_reads) {
                if (upto > 0) {
                    rsf_rr.wait(upto - 1);
                }
                if (*rsf_landed != rsf_rr.landed) {
                    *rsf_landed = rsf_rr.landed;
                }
            }
        }
    };
    if constexpr (RSF_GATHER != 0) {
        if (rsf_reads) {
            rsf_rr.issue_more();
        }
    }
    if constexpr (slots) {
        static_assert(act_here != wgt_here, "slots feed: one streamed operand on the reader");
        constexpr uint32_t cb_x = act_here ? cb_act_window : cb_weight_window;
        constexpr uint32_t win = act_here ? act_win : wgt_win;
        constexpr uint32_t win_bytes = act_here ? act_win_bytes : wgt_win_bytes;
        constexpr uint32_t tbytes = act_here ? act_tile_bytes : wgt_tile_bytes;
        constexpr uint32_t inner = act_here ? kb : bn;  // window layout: A r * kb + k, W k * bn + c
        const uint32_t x_base = act_here ? act_base : wgt_base;
        const uint32_t counts = x_base + total * win_bytes;  // count words for the flag writes, 16 B apart
        const uint32_t fb = gb_base + num_entries;
        const uint32_t role = get_arg_val<uint32_t>(fb);  // reader index: 0 = the line's first core
        const uint32_t lo = get_arg_val<uint32_t>(fb + 1), hi = get_arg_val<uint32_t>(fb + 2);
        const uint32_t ndst = get_arg_val<uint32_t>(fb + 3);
        const uint32_t landed_addr = get_semaphore(sem_feed), helper_addr = get_semaphore(sem_feed + 1);
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_addr);
        volatile tt_l1_ptr uint32_t* helpers = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(helper_addr);

        // push every landed window in order; entry e - 1's arrivals before entry e's windows (compute's order)
        uint32_t next_w = 0;
        auto ready = [&](uint32_t w) {
            invalidate_l1_cache();
            return *landed > w;
        };
        auto progress = [&](bool block) {
            while (next_w < total) {
                const uint32_t e = next_w / nkb;
                if (next_w % nkb == 0 && e > 0) {
                    if (block) {
                        rsf_pump(nkb);  // every resident chunk forwarded before a blocking arrival wait
                    }
                    service_arrivals(e, block);
                    if (next_arr < e) {
                        return;
                    }
                }
                if (!ready(next_w)) {
                    if (!block) {
                        return;
                    }
                    MaybeDeviceZoneScope("RD-WWAIT");
                    do {
                        rsf_pump(0);
                        service_arrivals(e + 1, false);
                    } while (!ready(next_w));
                }
                cb_reserve_back(cb_x, win);
                cb_push_back(cb_x, win);
                ++next_w;
                service_arrivals(e + 1, false);
            }
            if (block) {
                rsf_pump(nkb);
            }
            service_arrivals(num_entries, block);
        };

        if (role != 0xFFFF) {
            MaybeDeviceZoneScope("RD-FEED");
            const uint32_t p0 = role * win / NREAD, p1 = (role + 1) * win / NREAD;  // this reader's tiles
            if (role == 0) {
                for (uint32_t w = 0; w < total; ++w) {
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts + 16 * w) = w + 1;
                }
                (void)*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counts + 16 * (total - 1));
            }
            auto read_part = [&](uint32_t w) {
                if constexpr (RSF_GATHER != 0) {
                    noc_async_read_set_trid(STR_TRID0 + (w & 1));
                }
                const mrs::Entry en = mrs::entry(table_base, half, num_entries, w / nkb);
                const uint32_t blk = w % nkb, l1 = x_base + w * win_bytes;
                uint32_t q = p0 / inner, r = p0 % inner;
                if constexpr (act_here) {  // tile (q = row, r = k): the valid rows of band i
                    const uint32_t row0 = en.row_off + band_i * bm, nrows = mrs::band_valid(en.rows, band_i, bm);
                    for (uint32_t t = p0; t < p1; ++t) {
                        if (q < nrows) {
                            noc_async_read_page((row0 + q) * Kt + blk * kb + r, act, l1 + t * tbytes);
                        }
                        if (++r == inner) {
                            r = 0;
                            ++q;
                        }
                    }
                } else {  // tile (q = k, r = column): the valid columns of band j
                    const uint32_t col0 = en.col_off + band_j * bn, ncols = mrs::band_valid(en.cols, band_j, bn);
                    for (uint32_t t = p0; t < p1; ++t) {
                        if (r < ncols) {
                            noc_async_read_page((blk * kb + q) * Nt + col0 + r, wgt, l1 + t * tbytes);
                        }
                        if (++r == inner) {
                            r = 0;
                            ++q;
                        }
                    }
                }
            };
            read_part(0);
            for (uint32_t w = 0; w < total; ++w) {
                if constexpr (RSF_GATHER != 0) {
                    // window w's part landed. Polled, not blocked on (Perf 1 latency bucket, entry0_first): a feed
                    // reader at a resident line position < RSF_NC_READ also reads and forwards its resident chunks on
                    // this RISC; blocked here, it held its line's resident windows back (the W first pass of the
                    // feed readers' lines ended up to ~3 us late, glm53_q_a_proj_rows), so meanwhile it forwards
                    // every landed chunk and services the arrivals (both non-blocking).
                    const uint32_t tw = STR_TRID0 + (w & 1);
                    while (true) {
                        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                        if (ncrisc_noc_read_with_transaction_id_flushed(noc_index, tw)) {
                            break;
                        }
                        rsf_pump(0);
                        progress(false);
                    }
                    invalidate_l1_cache();
                } else {
                    noc_async_read_barrier();  // window w's part landed (the only reads outstanding)
                }
                if (w + 1 < total) {  // read-ahead: the next window's part while this one goes out
                    read_part(w + 1);
                }
                const uint32_t slot = x_base + w * win_bytes;
                if (role != 0) {  // helper: the part into the first core's slot, then count it there
                    const uint32_t src = slot + p0 * tbytes;
                    noc_async_write(src, get_noc_addr(lo & 0xFFFF, lo >> 16, src), (p1 - p0) * tbytes);
                    noc_async_write_barrier();
                    noc_semaphore_inc(get_noc_addr(lo & 0xFFFF, lo >> 16, helper_addr), 1);
                } else {  // first core: every helper part of w landed -> the whole window down the line
                    while (true) {
                        invalidate_l1_cache();
                        if (*helpers >= (NREAD - 1) * (w + 1)) {
                            break;
                        }
                        rsf_pump(0);
                        progress(false);
                    }
                    *landed = w + 1;
                    if (ndst) {
                        auto mc = [&](uint32_t addr) {
                            return get_noc_multicast_addr(lo & 0xFFFF, lo >> 16, hi & 0xFFFF, hi >> 16, addr);
                        };
                        noc_async_write_multicast(slot, mc(slot), win_bytes, ndst, true);  // linked to the flag
                        noc_semaphore_set_multicast(counts + 16 * w, mc(landed_addr), ndst, false);
                    }
                }
                rsf_pump(0);
                progress(false);
            }
        }
        progress(true);
        noc_async_write_barrier();
    } else {
        if constexpr (act_here || wgt_here) {
            if (act_send) {
                cb_reserve_back(cb_act_window, act_win);
            }
            if (wgt_send) {
                cb_reserve_back(cb_weight_window, wgt_win);
            }
            if (act_send || wgt_send) {
                issue(0, get_write_ptr(cb_act_window), get_write_ptr(cb_weight_window));
            }
        }
        for (uint32_t w = 0; w < total; ++w) {
            const uint32_t e = w / nkb, blk = w % nkb;
            if constexpr (RSF_GATHER != 0) {
                // deadlock guard: a streamed step w can block until compute consumed window w - 2, which needs every
                // line peer's chunk of resident window w - 2 at the last core
                if (rsf_sent < nkb || rsf_reads) {
                    rsf_pump(w >= 2 ? (w - 1 < nkb ? w - 1 : nkb) : 0);
                }
            }
            if constexpr (act_here || wgt_here) {
                MaybeDeviceZoneScope("RD-STREAM");
                if (act_send || wgt_send) {
                    if constexpr (RSF_GATHER != 0) {
                        // window w landed: polled, not blocked on, forwarding landed resident chunks and servicing
                        // arrivals meanwhile (non-blocking; as the slots feed's wait above, Perf 1 latency bucket)
                        const uint32_t tw = STR_TRID0 + (w & 1);
                        while (true) {
                            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                            if (ncrisc_noc_read_with_transaction_id_flushed(noc_index, tw)) {
                                break;
                            }
                            rsf_pump(0);
                            service_arrivals(e + 1, false);
                        }
                        invalidate_l1_cache();
                    } else {
                        noc_async_read_barrier();  // window w landed (the only reads outstanding)
                    }
                    if (w + 1 < total) {  // read-ahead: window w + 1 into the next slot while w multicasts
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
                }
                if constexpr (act_here) {
                    if (act_send) {
                        const uint32_t wp = get_write_ptr(cb_act_window);
                        act_sender->send(wp, wp, act_win_bytes);
                    } else {
                        cb_reserve_back(cb_act_window, act_win);
                        act_receiver->receive();
                    }
                    cb_push_back(cb_act_window, act_win);
                }
                if constexpr (wgt_here) {
                    if (wgt_send) {
                        const uint32_t wp = get_write_ptr(cb_weight_window);
                        wgt_sender->send(wp, wp, wgt_win_bytes);
                    } else {
                        cb_reserve_back(cb_weight_window, wgt_win);
                        wgt_receiver->receive();
                    }
                    cb_push_back(cb_weight_window, wgt_win);
                }
            }
            if constexpr (RSF_GATHER != 0) {
                // before the end of entry 0's blocking arrival wait (a line's relay), every chunk forwarded
                rsf_pump(e == 0 && blk == nkb - 1 ? nkb : 0);
            }
            service_arrivals(e + 1, false);
            if (blk == nkb - 1) {
                service_arrivals(e + 1, true);
            }
        }
    }
    if constexpr (RSF_GATHER != 0) {
        rsf_pump(nkb);
        noc_async_read_set_trid(0);
        noc_async_write_barrier();
    }

    // re-arm the arrival counters for the next call
    for (uint32_t d = 0; d < 2; ++d) {
        if (arrivals[d]) {
            noc_semaphore_inc(get_noc_addr(arrival_sem_addr[d]), 0u - arrivals[d]);
        }
    }
    noc_async_atomic_barrier();
}
