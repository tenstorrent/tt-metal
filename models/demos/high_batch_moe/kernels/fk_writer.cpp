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
// Arguments: kernel_args.FK_WRITER_CT / FK_WRITER_RT.
//   CT: NXR, XRING (x ring), XFUN, XC0, XTILE (x tile bytes), SCRATCH (scratch words), KTD, NS, HRING (h ring),
//     HFLAGS, HCRED, HCNT, XCNT, HTILE (h tile bytes), COUNTS (counts, L1), TABLE (slot table, L1), BK, XB, OWN,
//     K (slots), WRING (weight slots), WARR, FREEW, CHT, WTILE (weight tile bytes), PKE, RD, RMAX, XROW (x row bytes),
//     LISTS (lists, L1), X_READS (unused), WGU, WDN, HCOLF, then from CT_ACCESSORS the TensorAccessorArgs of x, the
//     token lists, the own slices.
//   RT: J, NEXP_G (the lane's experts), COLS (5) the group's NoC columns, ROWS (5) its NoC rows, X, LISTS (token
//     lists), OWN_SLICES, CH0 (this core's first chunk of an expert), X_READS x gather reads in flight
//     (StreamConfig.fk_x_reads / fk_x_rows_top; core 0: FK_XW0). FK_FIXED_READS omits X_READS
//     (kernel_args.FK_WRITER_FIXED_RT). FK_FEED needs X_READS and FEEDER (the feeder's NoC x | y << 8).
// Scratch words (16 B apart): 6 h tile flag, 7 x block flag (this RISC's).
#include "api/dataflow/dataflow_api.h"
#include "read_vc.hpp"
#include "mclink.hpp"

constexpr uint32_t xr_cb = tt::CBIndex::c_0;
constexpr uint32_t hr_cb = tt::CBIndex::c_2;
constexpr uint32_t xrm_cb = tt::CBIndex::c_7;
constexpr uint32_t xst_cb = tt::CBIndex::c_8;
constexpr uint32_t h_cb = tt::CBIndex::c_16;

void kernel_main() {
    constexpr uint32_t NXR = get_compile_time_arg_val(CT_NXR), xring = get_compile_time_arg_val(CT_XRING);
    constexpr uint32_t xfun = get_compile_time_arg_val(CT_XFUN), xc0 = get_compile_time_arg_val(CT_XC0);
    constexpr uint32_t xtile = get_compile_time_arg_val(CT_XTILE), scr = get_compile_time_arg_val(CT_SCRATCH);
    constexpr uint32_t KTD = get_compile_time_arg_val(CT_KTD), NS = get_compile_time_arg_val(CT_NS);
    constexpr uint32_t hring = get_compile_time_arg_val(CT_HRING), hflags = get_compile_time_arg_val(CT_HFLAGS);
    constexpr uint32_t hcred = get_compile_time_arg_val(CT_HCRED), hcnt = get_compile_time_arg_val(CT_HCNT);
    constexpr uint32_t xcnt = get_compile_time_arg_val(CT_XCNT), htile = get_compile_time_arg_val(CT_HTILE);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(CT_COUNTS), table_l1 = get_compile_time_arg_val(CT_TABLE);
    constexpr uint32_t BK = get_compile_time_arg_val(CT_BK), XB = get_compile_time_arg_val(CT_XB);
    constexpr bool OWN = get_compile_time_arg_val(CT_OWN) != 0;
    constexpr uint32_t K = get_compile_time_arg_val(CT_K), wring = get_compile_time_arg_val(CT_WRING);
    constexpr uint32_t warr_addr = get_compile_time_arg_val(CT_WARR), freew_addr = get_compile_time_arg_val(CT_FREEW);
    constexpr uint32_t CHT = get_compile_time_arg_val(CT_CHT), wtile = get_compile_time_arg_val(CT_WTILE);
    constexpr uint32_t PKE = get_compile_time_arg_val(CT_PKE), RD = get_compile_time_arg_val(CT_RD);
    constexpr uint32_t RMAX = get_compile_time_arg_val(CT_RMAX), xrow = get_compile_time_arg_val(CT_XROW);
    constexpr uint32_t idx_l1 = get_compile_time_arg_val(CT_LISTS);
#ifndef FK_XW0
#define FK_XW0 8
#endif
    constexpr uint32_t WGU = get_compile_time_arg_val(CT_WGU), WDN = get_compile_time_arg_val(CT_WDN);
    constexpr uint32_t hcolf = get_compile_time_arg_val(CT_HCOLF);
    constexpr auto xargs = TensorAccessorArgs<CT_ACCESSORS>();
    constexpr auto iargs = TensorAccessorArgs<xargs.next_compile_time_args_offset()>();
    constexpr auto wargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
    constexpr uint32_t NR = 5, NCOL = 5, NOWN = 4, PC = 4, NH = NOWN * NCOL, GC = NR * NCOL, HUB = GC - 1;
    constexpr uint32_t XRT = XB * BK;  // an x row's tiles
    constexpr uint32_t GU_PK = WGU / CHT, PK = (WGU + WDN) / CHT;
    constexpr uint32_t GTRID = 15;  // (NOC0 transaction ids: own chunks 1 .. RD, the x gather)
    static_assert(RD < GTRID && WGU % CHT == 0 && WDN % CHT == 0);

    const uint32_t J = get_arg_val<uint32_t>(RT_J), nexp_g = get_arg_val<uint32_t>(RT_NEXP_G);
    uint32_t cx[NCOL], ry[NR];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cx[i] = get_arg_val<uint32_t>(RT_COLS + i);
    }
    for (uint32_t i = 0; i < NR; ++i) {
        ry[i] = get_arg_val<uint32_t>(RT_ROWS + i);
    }
    const auto xs = TensorAccessor(xargs, get_arg_val<uint32_t>(RT_X), xrow);
    const auto is = TensorAccessor(iargs, get_arg_val<uint32_t>(RT_LISTS), RMAX * 32 * 4);
    const auto ws = TensorAccessor(wargs, get_arg_val<uint32_t>(RT_OWN_SLICES), wtile);
    const uint32_t CH0 = get_arg_val<uint32_t>(RT_CH0);
    const uint32_t C = J / NR, Y = J % NR;
    const uint32_t hx = cx[HUB / NR], hy = ry[HUB % NR];
    // x blocks this core gathers and tilizes a row of its own: block Y
    constexpr uint32_t NBK = 1;
    // (row 4 tilizes: core (c, 4) block c of every row; the owners gather nothing)
#ifdef FK_HUB_X
    const bool TIL = J == HUB;
#elif defined(FK_FEED)
    const bool TIL = Y == NR - 1 && C < FK_XA;  // (blocks FK_XA .. are the feeder's)
#else
    const bool TIL = Y == NR - 1;
#endif
    constexpr uint32_t FSTEP = 1;
#ifdef FK_HUB_X
    auto blk = [&](uint32_t) { return 0u; };
#else
    auto blk = [&](uint32_t) { return C; };
#endif
    auto mine = [&](uint32_t) { return true; };
    const uint32_t F0 = 0;
#ifdef FK_FIXED_READS
    constexpr uint32_t XWJ = FK_FIXED_READS;
#else
    const uint32_t XWJ = J == 0 ? FK_XW0 : get_arg_val<uint32_t>(RT_X_READS);
#endif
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

#ifdef FK_HUB_X
    constexpr uint32_t GW = FK_XA * BK;
#else
    constexpr uint32_t GW = BK;
#endif
    // ---- QG: x gather (0: next row, 1: its 32 token ids in -> the token rows, at most XW in flight, 2: landed)
    uint32_t g_n = TIL ? 0 : nexp_g, g_r = 0, g_q = 0, g_state = 0, g_i = 0, g_l1 = 0, g_b = 0;
    auto qg = [&]() -> bool {
        if (g_state == 1) {
            if (g_i == 0) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                    return false;
                }
                invalidate_l1_cache();
                cb_reserve_back(xrm_cb, GW);
                g_l1 = get_write_ptr(xrm_cb);
            }
            volatile tt_l1_ptr uint32_t* idx = W(idx_l1);
            bool did = false;
            noc_async_read_set_trid(GTRID);
            while (g_i < 32 && NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, GTRID) < XWJ) {
                const uint32_t off = blk(g_b) * GW * 64;
#ifndef WS_RVC_W
                ws_rvc::before(idx[g_i]);
#else
                ws_rvc::set(1);
#endif
                noc_async_read(xs.get_noc_addr(idx[g_i]) + off, g_l1, GW * 64);
                g_l1 += GW * 64;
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
            cb_push_back(xrm_cb, GW);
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
        if (g_n >= nexp_g || !cb_pages_reservable_at_back(xrm_cb, GW)) {
            return false;
        }
        noc_async_read_set_trid(GTRID);
        noc_async_read(is.get_noc_addr(order[g_n] & 0xFFFF) + g_r * 32 * 4, idx_l1, 32 * 4);
        noc_async_read_set_trid(0);
        g_state = 1;
        return true;
    };

    // ---- QF: this core's tilized x blocks into the hub's x ring, then their flags
#ifdef FK_HUB_X
    // The hub's reader multicasts from CB 8 directly.
    uint32_t f_q = total_rows;
#else
    uint32_t f_q = TIL ? F0 : total_rows;
#endif
    uint32_t f_seen = 0xFFFFFFFF, f_b = 0;
    bool f_out = false;
    auto qf = [&]() -> bool {
        if (f_out) {
            if (!ncrisc_noc_nonposted_writes_sent(noc_index)) {
                return false;
            }
            cb_pop_front(xst_cb, BK);
            if (++f_b == NBK) {
                f_b = 0;
                f_q += FSTEP;
            }
            f_out = false;
            return true;
        }
        if (f_q >= total_rows || !cb_pages_available_at_front(xst_cb, BK)) {
            return false;
        }
        if (f_seen != f_q) {
            // (row stamps: the block tilized, first seen)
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
        noc_async_write(get_read_ptr(xst_cb), get_noc_addr(hx, hy, xring + b * BK * xtile), BK * xtile);
        noc_async_write(scr + 7 * 16, get_noc_addr(hx, hy, xfun + b * 16), 4);

        f_out = true;
        return true;
    };

    // ---- the h hub (J 0, the rectangle's NOC0 start corner): QM multicasts h row q to the group once its 20 tiles
    // are in (HFLAGS) and all 25 cores consumed the slot's previous row (HCNT, atomic increments from the NCRISCs),
    // one linked chain at a time (BH-85); QZ frees rows = min(multicast, consumed here: scratch word 12) -> HCRED of
    // the 20 owners (east / south).
    McastGate mgate;
    const uint64_t all = get_noc_multicast_addr(cx[0], ry[0], cx[NCOL - 1], ry[NR - 1], 0);
    uint32_t m_h = 0;
#ifdef FK_FEED
    constexpr bool HHUB0 = false;  // (the feeder multicasts the h rows)
    const uint32_t fxy = get_arg_val<uint32_t>(RT_FEEDER), fx = fxy & 0xFF, fy = fxy >> 8;
#else
    constexpr bool HHUB0 = true;
#endif
    auto qm = [&]() -> bool {
        if (!HHUB0 || J != 0 || m_h >= total_rows || !mgate.ready(noc_index)) {
            return false;
        }
        const uint32_t s = m_h % NS;
        invalidate_l1_cache();
        for (uint32_t i = 0; i < NH; ++i) {
            if (*W(hflags + (s * NH + i) * 16) < m_h + 1) {
                return false;
            }
        }
        if (*W(hcnt + s * 16) < (GC - 1) * (m_h / NS)) {  // (24 consumers: the x hub runs no downs)
            return false;
        }

        *W(scr + 2 * 16) = m_h + 1;
        const uint32_t slot = hring + s * KTD * htile;
        noc_async_writes_flushed();  // (nothing else of this RISC's in flight during the linked chain)
        noc_async_write_multicast_loopback_src(slot, all | slot, KTD * htile, GC, WS_MC_LINKED);
        noc_async_write_multicast_loopback_src(scr + 2 * 16, all | (hcolf + s * NCOL * 16), 4, GC, false);
        mgate.issued(noc_index);

        ++m_h;
        return true;
    };
    uint32_t z_sent = 0;
    auto qz = [&]() -> bool {
        if (!HHUB0 || J != 0 || z_sent >= total_rows) {
            return false;
        }
        invalidate_l1_cache();
        uint32_t f = *W(scr + 12 * 16);  // (the hub's own consumed h rows)
        if (m_h < f) {
            f = m_h;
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

    while (true) {
        bool any = qm();
        any |= qz();
        any |= qv();
        any |= qf();
        any |= qg();
        any |= qo();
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
