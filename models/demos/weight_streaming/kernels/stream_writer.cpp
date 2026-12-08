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
        if (J != 0 || m_q >= total_rows) {
            return false;
        }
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
        noc_async_write_multicast_loopback_src(
            slot, get_noc_multicast_addr(mx0, my0, mx1, my1, slot), KTD * htile, GC, false);
        noc_async_write_multicast_loopback_src(
            scr + 2 * 16, get_noc_multicast_addr(mx0, my0, mx1, my1, hcolf + s * NCOL * 16), 4, GC, false);
        noc_async_writes_flushed();
        *W(scr + 3 * 16) = m_q + 1;
        ++m_q;
        return true;
    };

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
    while (true) {
        bool any = P(0, qx);
        any |= P(1, qp);
        any |= P(2, qc);
        any |= P(3, qm);
        if (!any && xq >= total_rows && pq >= total_rows && (!OWN || cr_sent >= total_rows) &&
            (J != 0 || m_q >= total_rows)) {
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
}
