// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream (stream.py): a group core's BRISC, NOC0. Core (C, Y) of a 5 x 5 group, J = 5 C + Y. It sends only
// what stays inside the group's rectangle on NOC0 (east / south of this core and the hub's multicasts); the NCRISC
// (stream_reader.cpp) sends everything that leaves the rectangle or goes west / north. A non-blocking loop over:
//   QX: this core's x rows (the expert rows q with q % 5 == C, tilized by the compute into CB 8) to the cores of its
//       row at and east of column C, each with its x ring flag; the row is published to the NCRISC (XAVAIL / XADDR),
//       which sends it west, and popped once the NCRISC is done (XDONE).
//   QP: the row's 8 partial tiles (CB 18) to the owners at and below row Y (2 tiles each into their landing slot,
//       then the landing flag); the NCRISC sends to the owners above (PAVAIL / PDONE).
//   QC (owners): this owner's landing credits (slots consumed) to the rows below it.
//   QM (hub, J 0, the rectangle's NOC0 multicast start corner): h row q, once its 20 tiles are in slot q % NS of the
//       hub's h ring (HFLAGS) and every core of the group consumed row q - NS (HCONS), multicast to the same slot of
//       the 25 cores, then its flag (HCOLF word 5 s) through the same command buffer; rows sent -> scratch word 3.
// The counts and the slot table are loaded by the NCRISC (counts word 0 set once they are in).
// CT: 0 KSL (this core's K tiles), 1 OWN, 2 x ring rows, 3 x ring, 4 x flags, 5 x credits, 6 x tile bytes, 7 landing
//     slots, 8 landing ring, 9 landing flags, 10 landing credits, 11 partial tile bytes, 12 scratch words, 13 KTD (h
//     tiles a row), 14 NS, 15 h ring, 16 HFLAGS, 17 h tile bytes, 18 counts (L1), 19 slot table (L1), 20 HCONS,
//     21 HCOLF.
// RT: 0 J, 1 the lane's experts, 2-6 the group's NoC columns, 7-11 its NoC rows, 12-15 its NOC0 multicast rectangle
//     (x0, y0, x1, y1).
// Scratch words (16 B apart): 0 x flag, 1 partial flag, 2 hub flag, 3 rows multicast, 4 PAVAIL, 5 PDONE, 8 XAVAIL,
// 9 XADDR, 10 XDONE (6, 7, 11 the NCRISC's flags).
#include "api/dataflow/dataflow_api.h"

// STREAM_SWAP (stream_reader.cpp): the hub is core 24 and multicasts from its NCRISC on NOC1; this BRISC takes every
// DRAM read on NOC0 - QG the x gather (CB 7), QO the own experts' weights (WARR), QD the row tiles' destination lists
// (a 2-slot ring for the NCRISC's row writes: scratch words 14 / 15) - plus the owners' h tiles to the hub (QA) and the
// NCRISC's consumed-row count to the hub and x credit to the columns east (QV: scratch words 12 / 13), all east / south
// inside the group on NOC0. CT (after 21): 22 K, 23 weight slots, 24 WARR, 25 FREEW, 26 CHT, 27 weight tile bytes,
// 28 PKE, 29 RD, 30 RMAX, 31 x row bytes, 32 lists (L1), 33 DCOLS, 34 x reads in flight, 35 HCRED, then
// TensorAccessorArgs of x, the token lists, the own slices, the destination lists. RT (after 15): 16 x, 17 token lists,
// 18 own slices, 19 destination lists, 20 K0, 21 CH0.
#ifdef STREAM_SWAP
constexpr uint32_t HUB = 24;
constexpr bool SWAPQ = true;
#else
constexpr uint32_t HUB = 0;
constexpr bool SWAPQ = false;
#endif

constexpr uint32_t xst_cb = tt::CBIndex::c_8;
constexpr uint32_t p_cb = tt::CBIndex::c_18;

void kernel_main() {
    constexpr uint32_t KSL = get_compile_time_arg_val(0);
    constexpr bool OWN = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t NXR = get_compile_time_arg_val(2), xring = get_compile_time_arg_val(3);
    constexpr uint32_t xflags = get_compile_time_arg_val(4), xcred = get_compile_time_arg_val(5);
    constexpr uint32_t xtile = get_compile_time_arg_val(6), D = get_compile_time_arg_val(7);
    constexpr uint32_t land = get_compile_time_arg_val(8), lflags = get_compile_time_arg_val(9);
    constexpr uint32_t lcred = get_compile_time_arg_val(10), ptile = get_compile_time_arg_val(11);
    constexpr uint32_t scr = get_compile_time_arg_val(12), KTD = get_compile_time_arg_val(13);
    constexpr uint32_t NS = get_compile_time_arg_val(14), hring = get_compile_time_arg_val(15);
    constexpr uint32_t hflags = get_compile_time_arg_val(16), htile = get_compile_time_arg_val(17);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(18), table_l1 = get_compile_time_arg_val(19);
    constexpr uint32_t hcons = get_compile_time_arg_val(20), hcolf = get_compile_time_arg_val(21);
    constexpr uint32_t NR = 5, NCOL = 5, NOWN = 4, NW = 8, LT = 2 * NR, NH = NOWN * NCOL, GC = NR * NCOL;
#ifdef STREAM_SPLITW
    constexpr uint32_t DCOLS = get_compile_time_arg_val(22);
    constexpr auto oargs = TensorAccessorArgs<23>();
    const auto os = TensorAccessor(oargs, get_arg_val<uint32_t>(16), 120 * 64);
    const uint32_t DS = get_arg_val<uint32_t>(17);
#endif

    const uint32_t J = get_arg_val<uint32_t>(0), nexp_g = get_arg_val<uint32_t>(1);
    uint32_t cx[NCOL], ry[NR];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cx[i] = get_arg_val<uint32_t>(2 + i);
    }
    for (uint32_t i = 0; i < NR; ++i) {
        ry[i] = get_arg_val<uint32_t>(7 + i);
    }
    const uint32_t mx0 = get_arg_val<uint32_t>(12), my0 = get_arg_val<uint32_t>(13);
    const uint32_t mx1 = get_arg_val<uint32_t>(14), my1 = get_arg_val<uint32_t>(15);
    const uint32_t C = J / NR, Y = J % NR;
    auto W = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };

    volatile tt_l1_ptr uint32_t* counts = W(counts_l1);
    volatile tt_l1_ptr uint32_t* order = W(table_l1) + 16;
    do {
        invalidate_l1_cache();
    } while (counts[0] == 0);
    uint32_t total_rows = 0;  // (the lane's experts' row tiles, in compute order)
    for (uint32_t n = 0; n < nexp_g; ++n) {
        total_rows += (counts[16 + (order[n] & 0xFFFF)] + 31) / 32;
    }

    // ---- QX: this core's x rows to the cores of its row at and east of column C
    uint32_t xq = C;
    bool x_pub = false;
    auto qx = [&]() -> bool {
        if (xq >= total_rows || !cb_pages_available_at_front(xst_cb, KSL)) {
            return false;
        }
        const uint32_t src = get_read_ptr(xst_cb);
        if (!x_pub) {
            if (xq >= NXR) {  // (the ring slot freed by every consumer at and east of C)
                invalidate_l1_cache();
                for (uint32_t t = C; t < NCOL; ++t) {
                    if (*W(xcred + t * 16) < xq - NXR + 1) {
                        return false;
                    }
                }
            }
            const uint32_t dst = xring + (xq % NXR) * KSL * xtile, fl = xflags + (xq % NXR) * 16;
            *W(scr) = xq + 1;
            for (uint32_t tc = C; tc < NCOL; ++tc) {
                noc_async_write(src, get_noc_addr(cx[tc], ry[Y], dst), KSL * xtile);
                noc_async_write(scr, get_noc_addr(cx[tc], ry[Y], fl), 4);
            }
            *W(scr + 9 * 16) = src;     // XADDR
            *W(scr + 8 * 16) = xq + 1;  // XAVAIL
            x_pub = true;
            return true;
        }
        invalidate_l1_cache();
        if (*W(scr + 10 * 16) < xq + 1) {  // XDONE
            return false;
        }
        noc_async_writes_flushed();
        cb_pop_front(xst_cb, KSL);
        xq += NCOL;
        x_pub = false;
        return true;
    };

    // ---- QP: partials to the owners at and below this row
    uint32_t pq = 0, po = Y;
    bool p_av = false;
    auto qp = [&]() -> bool {
        if (pq >= total_rows) {
            return false;
        }
        if (!p_av) {
            if (!cb_pages_available_at_front(p_cb, NW)) {
                return false;
            }
            p_av = true;
            *W(scr + 4 * 16) = pq + 1;  // PAVAIL
            *W(scr + 16) = pq + 1;
        }
        bool did = false;
        const uint32_t src = get_read_ptr(p_cb), s = pq % D;
        while (po < NOWN) {
            if (pq >= D) {  // (owner po freed landing slot s)
                invalidate_l1_cache();
                if (*W(lcred + po * 16) < pq - D + 1) {
                    return did;
                }
            }
            noc_async_write(
                src + 2 * po * ptile, get_noc_addr(cx[C], ry[po], land + (s * LT + 2 * Y) * ptile), 2 * ptile);
            noc_async_write(scr + 16, get_noc_addr(cx[C], ry[po], lflags + (s * NR + Y) * 16), 4);
            ++po;
            did = true;
        }
        invalidate_l1_cache();
        if (*W(scr + 5 * 16) < pq + 1) {  // PDONE
            return did;
        }
        noc_async_writes_flushed();
        cb_pop_front(p_cb, NW);
        ++pq;
        po = Y;
        p_av = false;
        return true;
    };

    // ---- QC (owners): landing credits to the rows below
    uint32_t cr_sent = 0;
    auto qc = [&]() -> bool {
        if constexpr (!OWN) {
            return false;
        }
        invalidate_l1_cache();
        const uint32_t c = *W(lcred + Y * 16);
        if (c <= cr_sent) {
            return false;
        }
        for (uint32_t o = Y + 1; o < NR; ++o) {
            noc_inline_dw_write(get_noc_addr(cx[C], ry[o], lcred + Y * 16), c);
        }
        cr_sent = c;
        return true;
    };

    // ---- QM (hub): h rows multicast to the group
    uint32_t m_q = 0;
    auto qm = [&]() -> bool {
#ifdef STREAM_SWAP
        return false;  // (the hub's NCRISC multicasts, on NOC1)
#endif
        if (J != 0 || m_q >= total_rows) {
            return false;
        }
#ifdef STREAM_MCLINK
        // STREAM_MCLINK (WS_MCLINK=1): BH-85 - a path-reserving multicast tree must not start while another tree
        // through the same routers is in flight, this hub's previous row included (a refused reservation a few hops in
        // can drop a flit and hang the NoC: stuck in noc_cmd_buf_ready). So a row is one linked chain (the slot's 8 KB
        // packets linked, the flag closing it: one path reservation), started only once the previous chain is
        // acknowledged, with nothing else of this RISC's in flight on its other command buffers
        if (!ncrisc_noc_nonposted_writes_flushed(noc_index)) {
            return false;
        }
#endif
        const uint32_t s = m_q % NS;
        invalidate_l1_cache();
        for (uint32_t i = 0; i < NH; ++i) {
            if (*W(hflags + (s * NH + i) * 16) < m_q + 1) {
                return false;
            }
        }
        if (m_q >= NS) {
            for (uint32_t k = 0; k < GC; ++k) {
                if (*W(hcons + k * 16) < m_q - NS + 1) {
                    return false;
                }
            }
        }
        *W(scr + 2 * 16) = m_q + 1;
        const uint32_t slot = hring + s * KTD * htile;
#ifdef STREAM_MCLINK
        noc_async_writes_flushed();
        constexpr bool LINK = true;
#else
        constexpr bool LINK = false;
#endif
        noc_async_write_multicast_loopback_src(
            slot, get_noc_multicast_addr(mx0, my0, mx1, my1, slot), KTD * htile, GC, LINK);
        noc_async_write_multicast_loopback_src(
            scr + 2 * 16, get_noc_multicast_addr(mx0, my0, mx1, my1, hcolf + s * NCOL * 16), 4, GC, false);
        noc_async_writes_flushed();
        *W(scr + 3 * 16) = m_q + 1;
        ++m_q;
        return true;
    };

    // ---- QY (WS_SPLITW): the far-half rows of each down row tile the NCRISC published (scratch words 12 / 13), posted
    // on NOC0: from the group east to the far DRAM column, never through another group's rectangle; word 14 the row
    // tiles whose writes have left
    uint32_t yb = 0;
    bool yb_out = false;
    auto qy = [&]() -> bool {
#ifdef STREAM_SPLITW
        if (yb >= total_rows) {
            return false;
        }
        if (yb_out) {
            if (!ncrisc_noc_posted_writes_sent(noc_index)) {
                return false;
            }
            *W(scr + 14 * 16) = yb + 1;
            ++yb;
            yb_out = false;
            return true;
        }
        invalidate_l1_cache();
        const uint32_t w = *W(scr + 13 * 16);
        if ((w >> 8) < yb + 1) {
            return false;
        }
        constexpr uint32_t seg = DCOLS * 64;
        const uint32_t side = get_absolute_logical_x() >= 6 ? 4 : 0;
        volatile tt_l1_ptr uint32_t* dst = W(STREAM_YDST);
        uint32_t l1 = *W(scr + 12 * 16);
        const uint32_t nr = w & 0xFF;
        for (uint32_t r = 0; r < nr; ++r, l1 += seg) {
            if ((dst[r] & 4) != side) {
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(l1, os.get_noc_addr(dst[r], DS * 64), seg);
            }
        }
        yb_out = true;
        return true;
#else
        return false;
#endif
    };

#ifdef STREAM_SWAP
    constexpr uint32_t K = get_compile_time_arg_val(22), wring = get_compile_time_arg_val(23);
    constexpr uint32_t warr_addr = get_compile_time_arg_val(24), freew_addr = get_compile_time_arg_val(25);
    constexpr uint32_t CHT = get_compile_time_arg_val(26), wtile = get_compile_time_arg_val(27);
    constexpr uint32_t PKE = get_compile_time_arg_val(28), RD = get_compile_time_arg_val(29);
    constexpr uint32_t RMAX = get_compile_time_arg_val(30), xrow = get_compile_time_arg_val(31);
    constexpr uint32_t idx_l1 = get_compile_time_arg_val(32), DCOLS = get_compile_time_arg_val(33);
    constexpr uint32_t XW = get_compile_time_arg_val(34) ? get_compile_time_arg_val(34) : 32;
    constexpr uint32_t hcred = get_compile_time_arg_val(35);
    constexpr auto xargs = TensorAccessorArgs<36>();
    constexpr auto iargs = TensorAccessorArgs<xargs.next_compile_time_args_offset()>();
    constexpr auto wargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
    constexpr auto dargs = TensorAccessorArgs<wargs.next_compile_time_args_offset()>();
    const auto xs = TensorAccessor(xargs, get_arg_val<uint32_t>(16), xrow);
    const auto is = TensorAccessor(iargs, get_arg_val<uint32_t>(17), RMAX * 32 * 4);
    const auto ws = TensorAccessor(wargs, get_arg_val<uint32_t>(18), wtile);
    const auto dls = TensorAccessor(dargs, get_arg_val<uint32_t>(19), RMAX * 32 * 4);
    const uint32_t K0 = get_arg_val<uint32_t>(20), CH0 = get_arg_val<uint32_t>(21);
    constexpr uint32_t xrm_cb = tt::CBIndex::c_7, h_cb = tt::CBIndex::c_16;
    constexpr uint32_t WGU = KSL * NW, WDN = KTD * DCOLS, GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;
    constexpr uint32_t GTRID = 15, YTRID = 13;  // (NOC0 transaction ids: own chunks 1 .. RD, lists, x gather)
    static_assert(RD < YTRID);
    const uint32_t hubx = cx[HUB / NR], huby = ry[HUB % NR];
    volatile tt_l1_ptr uint32_t* tab = W(table_l1);
    auto rows_of = [&](uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; };

    // ---- QG: x gather - this core's rows (q % 5 == C) of each expert, its K slice, into CB 7 (0: next row, 1: its
    // 32 token ids in -> the token rows, at most XW in flight, 2: the row's reads landed)
    const uint32_t koff = K0 * 64;
    uint32_t g_n = 0, g_r = 0, g_q = 0, g_state = 0, g_i = 0, g_l1 = 0;
    auto qg = [&]() -> bool {
        if (g_state == 1) {
            if (g_i == 0) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                    return false;
                }
                invalidate_l1_cache();
                cb_reserve_back(xrm_cb, KSL);
                g_l1 = get_write_ptr(xrm_cb);
            }
            volatile tt_l1_ptr uint32_t* idx = W(idx_l1);
            bool did = false;
            noc_async_read_set_trid(GTRID);
            while (g_i < 32 && NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, GTRID) < XW) {
                noc_async_read(xs.get_noc_addr(idx[g_i]) + koff, g_l1, KSL * 64);
                g_l1 += KSL * 64;
                ++g_i;
                did = true;
            }
            noc_async_read_set_trid(0);
            if (g_i == 32) {
                g_i = 0;
                g_state = 2;
            }
            return did;
        }
        if (g_state == 2) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                return false;
            }
            cb_push_back(xrm_cb, KSL);
            ++g_r;
            ++g_q;
            g_state = 0;
            return true;
        }
        while (true) {
            while (g_n < nexp_g && g_r >= rows_of(g_n)) {
                ++g_n;
                g_r = 0;
            }
            if (g_n >= nexp_g || g_q % NCOL == C) {
                break;
            }
            ++g_r;
            ++g_q;
        }
        if (g_n >= nexp_g || !cb_pages_reservable_at_back(xrm_cb, KSL)) {
            return false;
        }
        noc_async_read_set_trid(GTRID);
        noc_async_read(is.get_noc_addr(order[g_n] & 0xFFFF) + g_r * 32 * 4, idx_l1, 32 * 4);
        noc_async_read_set_trid(0);
        g_state = 1;
        return true;
    };

    // ---- QO: own experts' weights from DRAM into their slots (WARR: the packets landed; FREEW from the NCRISC)
    volatile tt_l1_ptr uint32_t* warr = W(warr_addr);
    volatile tt_l1_ptr uint32_t* freew = W(freew_addr);
    auto slot_addr = [&](uint32_t s, uint32_t u) {
        return u < GU_PK ? wring + (s * WGU + u * CHT) * wtile
                         : wring + (K * WGU + s * WDN + (u - GU_PK) * CHT) * wtile;
    };
    auto entry = [&](uint32_t s, uint32_t k) { return tab + tab[1 + K + s] + 4 * k; };
    uint32_t o_s = 0, o_k[K] = {}, o_issued = 0, o_landed = 0;
    bool o_busy = false;
    auto next_own = [&]() {
        invalidate_l1_cache();
        for (uint32_t t = 0; t < K; ++t) {
            const uint32_t s = (o_s + t) % K;
            while (o_k[s] < tab[1 + s] && ((entry(s, o_k[s])[0] >> 16) & 3) != 1) {
                ++o_k[s];
            }
            if (o_k[s] < tab[1 + s] && freew[s * 4] >= o_k[s]) {
                o_s = s;
                return true;
            }
        }
        return false;
    };
    auto qo = [&]() -> bool {
        bool did = false;
        if (!o_busy) {
            if (!next_own()) {
                return false;
            }
            o_busy = true;
            o_issued = o_landed = 0;
        }
        const uint32_t s = o_s, k = o_k[s];
        if (o_landed < o_issued) {
            if (ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + o_landed % RD)) {
                ++o_landed;
                warr[s * 4] = PK * k + o_landed;
                did = true;
            }
        }
        if (o_issued < PK && o_issued - o_landed < RD) {
            const uint32_t u = o_issued;
            const uint32_t q = entry(s, k)[3] * PKE + CH0 + u;  // (weights.slice_layout's chunk q: one DRAM bank)
            noc_async_read_set_trid(1 + u % RD);
            noc_async_read(ws.get_noc_addr((q / 8) * CHT * 8 + q % 8), slot_addr(s, u), CHT * wtile);
            noc_async_read_set_trid(0);
            ++o_issued;
            did = true;
        }
        if (o_landed >= PK) {
            o_busy = false;
            ++o_k[s];
            o_s = (s + 1) % K;
        }
        return did;
    };
    auto qo_done = [&]() {
        for (uint32_t s = 0; s < K; ++s) {
            if (o_k[s] < tab[1 + s]) {
                return false;
            }
        }
        return !o_busy;
    };

    // ---- QD: the row tiles' destination lists, in the NCRISC's row-write order, into the 2-slot ring
    uint32_t dl_n = 0, dl_e = 0, dl_r = 0;
    bool dl_busy = false;
    auto qd = [&]() -> bool {
        if (dl_busy) {
            if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, YTRID)) {
                return false;
            }
            *W(scr + 14 * 16) = dl_n + 1;
            ++dl_n;
            ++dl_r;
            dl_busy = false;
            return true;
        }
        if (dl_n >= total_rows) {
            return false;
        }
        if (dl_n >= 2) {
            invalidate_l1_cache();
            if (*W(scr + 15 * 16) < dl_n - 1) {  // (slot dl_n % 2 still holds list dl_n - 2)
                return false;
            }
        }
        while (dl_r >= rows_of(dl_e)) {
            ++dl_e;
            dl_r = 0;
        }
        noc_async_read_set_trid(YTRID);
        noc_async_read(dls.get_noc_addr(order[dl_e] & 0xFFFF) + dl_r * 128, idx_l1 + 256 + 128 * (dl_n % 2), 128);
        noc_async_read_set_trid(0);
        dl_busy = true;
        return true;
    };

    // ---- QA (owners): h tile of row q -> the hub's ring slot q % NS, then its flag (east / south: NOC0)
    uint32_t a_q = 0;
    constexpr uint32_t PC = 4;
    const uint32_t hidx = PC * C + Y;
    auto qa = [&]() -> bool {
        if constexpr (!OWN) {
            return false;
        }
        if (a_q >= total_rows || !cb_pages_available_at_front(h_cb, 1)) {
            return false;
        }
        if (a_q >= NS) {
            invalidate_l1_cache();
            if (*W(hcred) < a_q - NS + 1) {
                return false;
            }
        }
        const uint32_t s = a_q % NS;
        *W(scr + 6 * 16) = a_q + 1;
        noc_async_write(get_read_ptr(h_cb), get_noc_addr(hubx, huby, hring + (s * KTD + hidx) * htile), htile);
        noc_async_write(scr + 6 * 16, get_noc_addr(hubx, huby, hflags + (s * NH + hidx) * 16), 4);
        noc_async_writes_flushed();
        cb_pop_front(h_cb, 1);
        ++a_q;
        return true;
    };

    // ---- QV: the NCRISC's consumed-row count to the hub, its x credit to the columns east of it
    uint32_t hc_sent = 0, xc_sent = 0;
    auto qv = [&]() -> bool {
        bool did = false;
        invalidate_l1_cache();
        if (J != HUB) {
            const uint32_t v = *W(scr + 12 * 16);
            if (v > hc_sent) {
                noc_inline_dw_write(get_noc_addr(hubx, huby, hcons + J * 16), v);
                hc_sent = v;
                did = true;
            }
        }
        const uint32_t v = *W(scr + 13 * 16);
        if (v > xc_sent) {
            for (uint32_t t = C + 1; t < NCOL; ++t) {
                noc_inline_dw_write(get_noc_addr(cx[t], ry[Y], xcred + C * 16), v);
            }
            xc_sent = v;
            did = true;
        }
        return did;
    };
    auto swap_done = [&]() {
        return g_n >= nexp_g && g_state == 0 && qo_done() && dl_n >= total_rows && (!OWN || a_q >= total_rows) &&
               (J == HUB || hc_sent >= total_rows) && xc_sent >= total_rows;
    };
#else
    auto qg = []() { return false; };
    auto qo = qg, qd = qg, qa = qg, qv = qg;
    auto swap_done = []() { return true; };
#endif

#ifdef STREAM_PROF
    // (WS_PROF: per queue the cycles of calls that did work / found nothing, at stamp words 128 ..)
    uint32_t pb[4] = {0}, pn[4] = {0}, pi[4] = {0};
    auto wall = []() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    auto P = [&](uint32_t i, auto& f) -> bool {
        const uint32_t t0 = wall();
        const bool r = f();
        const uint32_t dt = wall() - t0;
        if (r) {
            pb[i] += dt;
            ++pn[i];
        } else {
            pi[i] += dt;
        }
        return r;
    };
    const uint32_t p_t0 = wall();
#else
    auto P = [](uint32_t, auto& f) -> bool { return f(); };
#endif
#ifdef STREAM_DBG
    // (WS_DBG: this RISC's queue state, rewritten every pass, for a hang dump - words 0 .. 127 of the core's debug
    // buffer; the NCRISC's at 128 ..)
    volatile tt_l1_ptr uint32_t* dbg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(STREAM_DBG);
    uint32_t dbg_it = 0;
#endif
    while (true) {
        bool any = P(0, qx);
        any |= P(1, qp);
        any |= P(2, qc);
        any |= P(3, qm);
        any |= qy();
        any |= qg();
        any |= qo();
        any |= qd();
        any |= qa();
        any |= qv();
#ifdef STREAM_DBG
        dbg[0] = ++dbg_it;
        dbg[1] = xq;
        dbg[2] = pq;
        dbg[3] = cr_sent;
        dbg[4] = m_q;
        dbg[5] = total_rows;
        dbg[6] = J;
        dbg[7] = nexp_g;
#ifdef STREAM_SWAP
        dbg[8] = g_n;
        dbg[9] = g_r;
        dbg[10] = g_q;
        dbg[11] = g_state;
        dbg[12] = g_i;
        dbg[13] = o_s;
        dbg[14] = o_busy;
        dbg[15] = o_issued;
        dbg[16] = o_landed;
        for (uint32_t s = 0; s < K && s < 8; ++s) {
            dbg[17 + s] = o_k[s];
        }
        dbg[25] = dl_n;
        dbg[26] = dl_e;
        dbg[27] = dl_r;
        dbg[28] = dl_busy;
        dbg[29] = a_q;
        dbg[30] = hc_sent;
        dbg[31] = xc_sent;
#endif
        dbg[32] = noc_reads_num_issued[noc_index];
        dbg[33] = noc_nonposted_writes_num_issued[noc_index];
        dbg[34] = noc_nonposted_writes_acked[noc_index];
        dbg[35] = noc_posted_writes_num_issued[noc_index];
        dbg[36] = noc_nonposted_atomics_acked[noc_index];
#endif
        if (!any && xq >= total_rows && pq >= total_rows && (!OWN || cr_sent >= total_rows) &&
            (SWAPQ || J != 0 || m_q >= total_rows) && swap_done()
#ifdef STREAM_SPLITW
            && yb >= total_rows
#endif
        ) {
            break;
        }
    }
#ifdef STREAM_PROF
    {
        volatile tt_l1_ptr uint32_t* prof = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(STREAM_PROF);
        for (uint32_t i = 0; i < 4; ++i) {
            prof[128 + 2 * i] = pb[i];
            prof[129 + 2 * i] = pn[i];
            prof[140 + i] = pi[i];
        }
        prof[150] = wall() - p_t0;
    }
#endif
    noc_async_write_barrier();
    noc_async_atomic_barrier();
#ifdef STREAM_SWAP
    noc_async_read_barrier();
#endif
#ifdef STREAM_SPLITW
    // the NOC0 rows' fence: an acknowledged 4-B write into each far-half bank (spare rows STREAM_FENCE_ROW + 8 ..)
    // behind them on the same NoC; its acknowledgements cross other groups' rectangles on NOC0, so only once every hub
    // of the chip is past its last multicast (the NCRISC's barrier, word 18)
    noc_async_posted_writes_flushed();
    if (J == 0) {
        *W(scr + 16 * 16) = 1;  // (this hub's multicasts acknowledged: the write barrier above)
    }
    do {
        invalidate_l1_cache();
    } while (*W(scr + 18 * 16) == 0);
    const uint32_t fside = get_absolute_logical_x() >= 6 ? 4 : 0;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t p = STREAM_FENCE_ROW + 8 + i;
        if ((p & 4) != fside) {
            noc_async_write(scr + 16 * 16, os.get_noc_addr(p), 4);
        }
    }
    noc_async_write_barrier();
#endif
}
