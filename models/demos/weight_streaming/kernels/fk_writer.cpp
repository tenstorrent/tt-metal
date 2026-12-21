// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream, full K (stream.py with GroupConfig.fk): a group core's BRISC, NOC0 - every DRAM read, and every
// send to the hub (core 24, the rectangle's NOC1 multicast start corner: east / south of every core). The NCRISC
// (fk_reader.cpp) takes the fabric, the result rows and, on the hub, the group's multicasts. Core (C, Y) of a 5 x 5
// group, J = 5 C + Y. A non-blocking loop over:
//   QG: x gather - K block Y (BK tiles) of the expert rows q % 5 == C from the row-major x in DRAM into CB 7 (via the
//       token lists; at most XW token-row reads in flight).
//   QF: each tilized block (CB 8, from the compute) into slot q % NXR, block Y of the hub's x ring, then its flag
//       (XFUN), once the hub freed that slot (XC0).
//   QA (owners): the h tile of row q (CB 16) into slot q % NS of the hub's h ring at index 4 C + Y, then its flag
//       (HFLAGS), once the hub freed row q - NS (HCRED).
//   QV: each row this core consumed - x (owners, CB 0) and h (CB 2) - counted at the hub with an atomic increment
//       of XCNT word q % NXR / HCNT word q % NS.
//   QO: the chip's own experts' weights from DRAM into their slots (WARR the packets landed; FREEW from the NCRISC).
// CT: 0 NXR, 1 x ring, 2 XFUN, 3 XC0, 4 x tile bytes, 5 scratch words, 6 KTD, 7 NS, 8 h ring, 9 HFLAGS, 10 HCRED,
//     11 HCNT, 12 XCNT, 13 h tile bytes, 14 counts (L1), 15 slot table (L1), 16 BK, 17 XB, 18 OWN, 19 K (slots),
//     20 weight slots, 21 WARR, 22 FREEW, 23 CHT, 24 weight tile bytes, 25 PKE, 26 RD, 27 RMAX, 28 x row bytes,
//     29 lists (L1), 30 (unused), 31 WGU, 32 WDN, then TensorAccessorArgs of x, the token lists, the own slices.
// RT: 0 J, 1 the lane's experts, 2-6 the group's NoC columns, 7-11 its NoC rows, 12 x, 13 token lists, 14 own slices,
//     15 CH0 (this core's first chunk of an expert), 16 x gather reads in flight (StreamConfig.fk_x_reads /
//     fk_x_rows_top; core 0: FK_XW0).
// Scratch words (16 B apart): 6 h tile flag, 7 x block flag (this RISC's).
#include "api/dataflow/dataflow_api.h"
#include "read_vc.hpp"
#include "mclink.hpp"
#include "rowts.hpp"

constexpr uint32_t xr_cb = tt::CBIndex::c_0;
constexpr uint32_t hr_cb = tt::CBIndex::c_2;
constexpr uint32_t xrm_cb = tt::CBIndex::c_7;
constexpr uint32_t xst_cb = tt::CBIndex::c_8;
constexpr uint32_t h_cb = tt::CBIndex::c_16;

void kernel_main() {
    constexpr uint32_t NXR = get_compile_time_arg_val(0), xring = get_compile_time_arg_val(1);
    constexpr uint32_t xfun = get_compile_time_arg_val(2), xc0 = get_compile_time_arg_val(3);
    constexpr uint32_t xtile = get_compile_time_arg_val(4), scr = get_compile_time_arg_val(5);
    constexpr uint32_t KTD = get_compile_time_arg_val(6), NS = get_compile_time_arg_val(7);
    constexpr uint32_t hring = get_compile_time_arg_val(8), hflags = get_compile_time_arg_val(9);
    constexpr uint32_t hcred = get_compile_time_arg_val(10), hcnt = get_compile_time_arg_val(11);
    constexpr uint32_t xcnt = get_compile_time_arg_val(12), htile = get_compile_time_arg_val(13);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(14), table_l1 = get_compile_time_arg_val(15);
    constexpr uint32_t BK = get_compile_time_arg_val(16), XB = get_compile_time_arg_val(17);
    constexpr bool OWN = get_compile_time_arg_val(18) != 0;
    constexpr uint32_t K = get_compile_time_arg_val(19), wring = get_compile_time_arg_val(20);
    constexpr uint32_t warr_addr = get_compile_time_arg_val(21), freew_addr = get_compile_time_arg_val(22);
    constexpr uint32_t CHT = get_compile_time_arg_val(23), wtile = get_compile_time_arg_val(24);
    constexpr uint32_t PKE = get_compile_time_arg_val(25), RD = get_compile_time_arg_val(26);
    constexpr uint32_t RMAX = get_compile_time_arg_val(27), xrow = get_compile_time_arg_val(28);
    constexpr uint32_t idx_l1 = get_compile_time_arg_val(29);
#ifndef FK_XW0
#define FK_XW0 8
#endif
    constexpr uint32_t XW0 = FK_XW0;
    constexpr uint32_t WGU = get_compile_time_arg_val(31), WDN = get_compile_time_arg_val(32);
    constexpr uint32_t hcolf = get_compile_time_arg_val(33);
    constexpr auto xargs = TensorAccessorArgs<34>();
    constexpr auto iargs = TensorAccessorArgs<xargs.next_compile_time_args_offset()>();
    constexpr auto wargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
#ifndef FK_NOWN
#define FK_NOWN 4  // (owner rows: 5 when PAIRS > 20 - row 4 owns pairs too; GroupConfig.fk_nown)
#endif
    constexpr uint32_t NR = 5, NCOL = 5, NOWN = FK_NOWN, PC = 4, NH = NOWN * NCOL, GC = NR * NCOL, HUB = GC - 1;
    // (GroupConfig.fk: BKT this core's x block tiles - the last block's are fewer; NOWNERS the owners = h tiles a row,
    // ND the cores with down columns = the h rows' consumers)
#ifndef FK_BKT
#define FK_BKT BK
#endif
#ifndef FK_NOWNERS
#define FK_NOWNERS NH
#endif
#ifndef FK_ND
#define FK_ND (GC - 1)
#endif
    constexpr uint32_t BKT = FK_BKT, NOWNERS = FK_NOWNERS, ND = FK_ND;
    constexpr uint32_t XRT = XB * BK;  // an x row's tiles
    constexpr uint32_t GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;
    constexpr uint32_t GTRID = 15;  // (NOC0 transaction ids: own chunks 1 .. RD, the x gather)
    static_assert(RD < GTRID && WGU % CHT == 0 && WDN % CHT == 0);

    const uint32_t J = get_arg_val<uint32_t>(0), nexp_g = get_arg_val<uint32_t>(1);
    uint32_t cx[NCOL], ry[NR];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cx[i] = get_arg_val<uint32_t>(2 + i);
    }
    for (uint32_t i = 0; i < NR; ++i) {
        ry[i] = get_arg_val<uint32_t>(7 + i);
    }
    const auto xs = TensorAccessor(xargs, get_arg_val<uint32_t>(12), xrow);
    const auto is = TensorAccessor(iargs, get_arg_val<uint32_t>(13), RMAX * 32 * 4);
    const auto ws = TensorAccessor(wargs, get_arg_val<uint32_t>(14), wtile);
    const uint32_t CH0 = get_arg_val<uint32_t>(15);
    const uint32_t C = J / NR, Y = J % NR;
    const uint32_t hx = cx[HUB / NR], hy = ry[HUB % NR];
    // x blocks this core gathers and tilizes a row of its own: block Y
    constexpr uint32_t NBK = 1;
#ifdef FK_T4
    // (row 4 tilizes: core (c, 4) block c of every row; the owners gather nothing)
#ifdef FK_FEED
    const bool TIL = Y == NR - 1 && C < FK_XA;  // (blocks FK_XA .. are the feeder's)
#else
    const bool TIL = Y == NR - 1;
#endif
    constexpr uint32_t FSTEP = 1;
    auto blk = [&](uint32_t) { return C; };
    auto mine = [&](uint32_t) { return true; };
    const uint32_t F0 = 0;
#else
    const bool TIL = true;
    constexpr uint32_t FSTEP = NCOL;
    auto blk = [&](uint32_t) { return Y; };
    auto mine = [&](uint32_t q) { return q % NCOL == C; };
    const uint32_t F0 = C;
#endif
    // (the h hub's BRISC loop is longer: more gather reads in flight keep its gather on time)
    const uint32_t XWJ = J == 0 ? XW0 : get_arg_val<uint32_t>(16);  // (x reads in flight: core 0's FK_XW0, else RT 16)
    auto W = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };

    volatile tt_l1_ptr uint32_t* counts = W(counts_l1);
    volatile tt_l1_ptr uint32_t* tab = W(table_l1);
    volatile tt_l1_ptr uint32_t* order = tab + 16;
    do {
        invalidate_l1_cache();
    } while (counts[0] == 0);
    auto rows_of = [&](uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; };
    uint32_t total_rows = 0;  // (the lane's experts' row tiles, in compute order)
    for (uint32_t n = 0; n < nexp_g; ++n) {
        total_rows += rows_of(n);
    }
    RTS_INIT(total_rows);

    // ---- QG: x gather (0: next row, 1: its 32 token ids in -> the token rows, at most XW in flight, 2: landed)
    uint32_t g_n = TIL ? 0 : nexp_g, g_r = 0, g_q = 0, g_state = 0, g_i = 0, g_l1 = 0, g_b = 0;
    auto qg = [&]() -> bool {
        if (g_state == 1) {
            if (g_i == 0) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                    return false;
                }
                invalidate_l1_cache();
                cb_reserve_back(xrm_cb, BKT);
                g_l1 = get_write_ptr(xrm_cb);
            }
            volatile tt_l1_ptr uint32_t* idx = W(idx_l1);
            bool did = false;
            noc_async_read_set_trid(GTRID);
            while (g_i < 32 && NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, GTRID) < XWJ) {
                const uint32_t off = blk(g_b) * BK * 64;
#if defined(FK_KO) && (FK_KO & 1)
                noc_async_read(get_noc_addr(my_x[noc_index], my_y[noc_index], g_l1), g_l1, BKT * 64);  // (scratch)
#else
#ifndef WS_RVC_W
                ws_rvc::before(idx[g_i]);
#else
                ws_rvc::set(1);
#endif
                noc_async_read(xs.get_noc_addr(idx[g_i]) + off, g_l1, BKT * 64);
#endif
                g_l1 += BKT * 64;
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
            cb_push_back(xrm_cb, BKT);
            if (++g_b == NBK) {
                g_b = 0;
                ++g_r;
                ++g_q;
            }
            g_state = 0;
            return true;
        }
        while (true) {
            while (g_n < nexp_g && g_r >= rows_of(g_n)) {
                ++g_n;
                g_r = 0;
            }
            if (g_n >= nexp_g || mine(g_q)) {
                break;
            }
            ++g_r;
            ++g_q;
        }
        if (g_n >= nexp_g || !cb_pages_reservable_at_back(xrm_cb, BKT)) {
            return false;
        }
        noc_async_read_set_trid(GTRID);
        noc_async_read(is.get_noc_addr(order[g_n] & 0xFFFF) + g_r * 32 * 4, idx_l1, 32 * 4);
        noc_async_read_set_trid(0);
        g_state = 1;
        return true;
    };

    // ---- QF: this core's tilized x blocks into the hub's x ring, then their flags
    uint32_t f_q = TIL ? F0 : total_rows, f_seen = 0xFFFFFFFF, f_b = 0;
    bool f_out = false;
    auto qf = [&]() -> bool {
        if (f_out) {
            if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            cb_pop_front(xst_cb, BKT);
            if (++f_b == NBK) {
                f_b = 0;
                f_q += FSTEP;
            }
            f_out = false;
            return true;
        }
        if (f_q >= total_rows || !cb_pages_available_at_front(xst_cb, BKT)) {
            return false;
        }
        if (f_seen != f_q) {
            RTS(2, f_q);  // (row stamps: the block tilized, first seen)
            f_seen = f_q;
        }
        if (f_q >= NXR) {
            invalidate_l1_cache();
            if (*W(xc0) < f_q - NXR + 1) {
                return false;
            }
        }
        const uint32_t b = (f_q % NXR) * XB + blk(f_b);
        *W(scr + 7 * 16) = f_q + 1;
        noc_async_write(get_read_ptr(xst_cb), get_noc_addr(hx, hy, xring + b * BK * xtile), BKT * xtile);
        noc_async_write(scr + 7 * 16, get_noc_addr(hx, hy, xfun + b * 16), 4);
        RTS(1, f_q);
        f_out = true;
        return true;
    };

    // ---- the h hub (J 0, the rectangle's NOC0 start corner): QM multicasts h row q to the group once its 20 tiles
    // are in (HFLAGS) and all 25 cores consumed the slot's previous row (HCNT, atomic increments from the NCRISCs),
    // one linked chain at a time (BH-85); QZ frees rows = min(multicast, consumed here: scratch word 12) -> HCRED of
    // the 20 owners (east / south).
    McastGate mgate;
    const bool split_h = cx[1] != cx[0] + 1;
    const uint64_t all = get_noc_multicast_addr(cx[0], ry[0], cx[split_h ? 0 : NCOL - 1], ry[NR - 1], 0);
    const uint32_t local_h = split_h ? NR : GC;
    uint32_t m_h = 0;
#ifdef FK_FEED
    constexpr bool HHUB0 = false;  // (the feeder multicasts the h rows)
    const uint32_t fxy = get_arg_val<uint32_t>(17), fx = fxy & 0xFF, fy = fxy >> 8;
#else
    constexpr bool HHUB0 = true;
#endif
    auto qm = [&]() -> bool {
        if (!HHUB0 || J != 0 || m_h >= total_rows || !mgate.ready(noc_index)) {
            return false;
        }
        const uint32_t s = m_h % NS;
        invalidate_l1_cache();
        for (uint32_t i = 0; i < NOWNERS; ++i) {
            if (*W(hflags + (s * NH + i) * 16) < m_h + 1) {
                return false;
            }
        }
        if (*W(hcnt + s * 16) < ND * (m_h / NS)) {  // (the cores with down columns: never the x hub)
            return false;
        }
        RTS(12, m_h);
        *W(scr + 2 * 16) = m_h + 1;
        const uint32_t slot = hring + s * KTD * htile;
        noc_async_writes_flushed();  // (nothing else of this RISC's in flight during the linked chain)
#if defined(FK_KO) && (FK_KO & 32)
        constexpr uint32_t hbytes = 64;
#else
        constexpr uint32_t hbytes = KTD * htile;
#endif
        if (split_h) {
            const uint64_t east = get_noc_multicast_addr(cx[1], ry[0], cx[NCOL - 1], ry[NR - 1], 0);
            noc_async_write_multicast(slot, east | slot, hbytes, GC - NR, WS_MC_LINKED);
            noc_async_write_multicast(scr + 2 * 16, east | (hcolf + s * NCOL * 16), 4, GC - NR, false);
            mgate.issued(noc_index);
            noc_async_write_barrier();
            mgate.wait(noc_index);
        }
        noc_async_write_multicast_loopback_src(slot, all | slot, hbytes, local_h, WS_MC_LINKED);
        noc_async_write_multicast_loopback_src(scr + 2 * 16, all | (hcolf + s * NCOL * 16), 4, local_h, false);
        mgate.issued(noc_index);
        noc_async_write_barrier();
        RTS(13, m_h);
        ++m_h;
        return true;
    };
    uint32_t z_sent = 0;
    auto qz = [&]() -> bool {
        if (!HHUB0 || J != 0 || z_sent >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
#ifndef FK_HHUB_DN
#define FK_HHUB_DN 1
#endif
        uint32_t f = m_h;
        if constexpr (FK_HHUB_DN) {
            f = *W(scr + 12 * 16);  // (the hub's own consumed h rows: owners overwrite its slot, its CB 2's rows)
            if (m_h < f) {
                f = m_h;
            }
        } else {
            // (a hub without down columns consumes no h row: a slot is free once its multicast has left L1 - the
            // consumers' copies are only rewritten by the next multicast, gated on HCNT)
            noc_async_writes_flushed();
        }
        if (f <= z_sent) {
            return false;
        }
        *W(hcred) = f;
        for (uint32_t c = 0; c < NCOL; ++c) {
            for (uint32_t o = 0; o < NOWN; ++o) {
                if (c != 0 || o != 0) {
                    noc_inline_dw_write(get_noc_addr(cx[c], ry[o], hcred), f);
                }
            }
        }
        z_sent = f;
        return true;
    };

    // ---- QV (owners): consumed x rows (the compute's acknowledged pages of CB 0) counted at the x hub
    uint32_t x_pages = 0, x_cons = 0;
    const uintptr_t xacked = (uintptr_t)get_cb_tiles_acked_ptr(xr_cb);
    uint16_t x_last = (uint16_t)reg_read(xacked);
    auto qv = [&]() -> bool {
        bool did = false;
        if constexpr (OWN) {
            const uint16_t a = (uint16_t)reg_read(xacked);
            x_pages += (uint16_t)(a - x_last);
            x_last = a;
            while (x_pages / XRT > x_cons) {
                noc_semaphore_inc(get_noc_addr(hx, hy, xcnt + (x_cons % NXR) * 16), 1);
#ifdef FK_FEED
                noc_semaphore_inc(get_noc_addr(fx, fy, xcnt + (x_cons % NXR) * 16), 1);  // (the feeder's slot)
#endif
                ++x_cons;
                did = true;
            }
        }
        return did;
    };

    // ---- QO: own experts' weights from DRAM into their slots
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
        if constexpr (PK == 0) {
            return false;  // (the x hub holds no weights)
        }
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
#ifndef WS_RVC_X
            ws_rvc::before(q);
#else
            ws_rvc::set(1);
#endif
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
        if constexpr (PK == 0) {
            return true;
        }
        for (uint32_t s = 0; s < K; ++s) {
            if (o_k[s] < tab[1 + s]) {
                return false;
            }
        }
        return !o_busy;
    };

#ifdef STREAM_DBG
    volatile tt_l1_ptr uint32_t* dbg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(STREAM_DBG);
    uint32_t dbg_it = 0;
#endif
    while (true) {
        bool any = qm();
        any |= qz();
        any |= qv();
        any |= qf();
        any |= qg();
        any |= qo();
#ifdef STREAM_DBG
        dbg[0] = ++dbg_it;
        dbg[1] = g_n;
        dbg[2] = g_q;
        dbg[3] = g_state;
        dbg[4] = f_q;
        dbg[5] = f_out;
        dbg[6] = m_h;
        dbg[7] = x_cons;
        dbg[8] = z_sent;
        dbg[9] = total_rows;
        dbg[10] = J;
        dbg[11] = o_busy;
        dbg[12] = XWJ;
        dbg[13] = g_i;
        dbg[14] = g_r;
        dbg[15] = NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, GTRID);
        dbg[16] = counts[0];
        dbg[33] = noc_nonposted_writes_num_issued[noc_index];
        dbg[34] = noc_nonposted_writes_acked[noc_index];
#endif
        if (!any && g_n >= nexp_g && g_state == 0 && f_q >= total_rows && !f_out && (!OWN || x_cons >= total_rows) &&
            (!HHUB0 || J != 0 || (m_h >= total_rows && z_sent >= total_rows)) && qo_done()) {
            break;
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    noc_async_read_barrier();
    ws_rvc::restore();
}
