// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The expert stream, full K with a feeder (StreamConfig.fk_feed): a core outside the group, in the mux column on the
// group's top row (one NOC0 hop west of the rectangle's NOC0 start corner; three on the east half, across the DRAM
// column). It takes K blocks XA .. XB - 1 of every x row (the x hub keeps blocks 0 .. XA - 1 on NOC1) and the group's
// h rows (from core 0's BRISC): the group's NOC0 multicaster, its x and h chains one at a time through one gate
// (BH-85: kernels/mclink.hpp). Built twice (FEED_ROLE):
//   FEED_ROLE 0, BRISC (NOC0): loads the counts and the lane's slot table (word 0 of the counts tells the compute they
//     are in), then a non-blocking loop over:
//     QM h: row q once its 20 tiles are in slot q % NS of this core's h ring (HFLAGS) and the 24 consumers freed the
//        slot's previous row (HCNT) -> slot q % NS of the 25 cores + flag (HCOLF);
//     QZ: h rows whose multicast is acknowledged -> HCRED of the 20 owners (they may refill this core's slot);
//     QX x: row q's blocks (CB 8, W tiles) once the 20 owners freed ring slot q % NXR (XCNT, atomic increments) ->
//        blocks XA .. of slot q % NXR of the owners' x rings + flag (XFLAGS2); CB 8 popped once acknowledged;
//     QG: the gather - blocks XA .. of the row's 32 token rows (one read a token row) into CB 7, XW reads in flight.
//   FEED_ROLE 1, compute: tilizes each row (CB 7 -> CB 8, W tiles).
// Stamps (RT 16 / compute RT 1): 0 start, 1 x multicast cycles, 2 h multicast cycles, 3 rows ready but slot busy
// (XCNT), 4 x rows issued, 5 h rows issued, 8 tilize start, 9 input waits, 10 output waits, 11 tilize end, 63 end.
// CT (role 0): 0 NXR, 1 XA, 2 XB, 3 BK, 4 x tile bytes, 5 x ring, 6 XFLAGS2, 7 XCNT, 8 scratch, 9 KTD, 10 NS,
//     11 h ring, 12 HFLAGS, 13 HCOLF, 14 HCRED, 15 HCNT, 16 h tile bytes, 17 counts (L1), 18 slot table (L1),
//     19 lists (L1), 20 RMAX, 21 NEXP, 22 x row bytes, 23 XW, 24 table page bytes, then TensorAccessorArgs of x, the
//     token lists, the counts, the tables. RT: 0 g, 1 the lane's experts, 2-6 the group's NoC columns, 7-11 its NoC
//     rows, 12 x, 13 token lists, 14 counts, 15 tables, 16 stamps.
// CT (role 1): 0 W, 1 counts (L1), 2 compute order (L1). RT: 0 the lane's experts, 1 stamps.
#include <cstdint>
#if FEED_ROLE == 1
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#else
#include "api/dataflow/dataflow_api.h"
#include "mclink.hpp"
#endif

constexpr uint32_t xrm_cb = tt::CBIndex::c_7, xst_cb = tt::CBIndex::c_8;

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

#if FEED_ROLE == 1
void kernel_main() {
    constexpr uint32_t W = get_compile_time_arg_val(0);
    constexpr uint32_t counts_l1 = get_compile_time_arg_val(1), order_l1 = get_compile_time_arg_val(2);
    volatile uint32_t* counts = reinterpret_cast<volatile uint32_t*>(counts_l1);
    volatile uint32_t* order = reinterpret_cast<volatile uint32_t*>(order_l1);
    const uint32_t nexp_g = get_arg_val<uint32_t>(0);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(1));
    compute_kernel_hw_startup(xrm_cb, xst_cb);
    while (counts[0] == 0) {
    }
    uint32_t rows = 0;
    for (uint32_t n = 0; n < nexp_g; ++n) {
        rows += (counts[16 + (order[n] & 0xFFFF)] + 31) / 32;
    }
    UNPACK(st[8] = wall());
    DataflowBuffer xrm_dfb(xrm_cb), xst_dfb(xst_cb);
    uint32_t t_in = 0, t_out = 0;
    for (uint32_t q = 0; q < rows; ++q) {
        uint32_t a = wall();
        cb_wait_front(xrm_cb, W);
        t_in += wall() - a;
        a = wall();
        cb_reserve_back(xst_cb, W);
        t_out += wall() - a;
        compute_kernel_lib::tilize<W, xrm_cb, xst_cb>(xrm_dfb, xst_dfb, 1);
    }
    UNPACK(st[9] = t_in);
    PACK(st[10] = t_out);
    PACK(st[11] = wall());
}
#else
void kernel_main() {
    constexpr uint32_t NXR = get_compile_time_arg_val(0), XA = get_compile_time_arg_val(1);
    constexpr uint32_t XB = get_compile_time_arg_val(2), BK = get_compile_time_arg_val(3);
    constexpr uint32_t xtile = get_compile_time_arg_val(4), xring = get_compile_time_arg_val(5);
    constexpr uint32_t xflags2 = get_compile_time_arg_val(6), xcnt = get_compile_time_arg_val(7);
    constexpr uint32_t scr = get_compile_time_arg_val(8), KTD = get_compile_time_arg_val(9);
    constexpr uint32_t NS = get_compile_time_arg_val(10), hring = get_compile_time_arg_val(11);
    constexpr uint32_t hflags = get_compile_time_arg_val(12), hcolf = get_compile_time_arg_val(13);
    constexpr uint32_t hcred = get_compile_time_arg_val(14), hcnt = get_compile_time_arg_val(15);
    constexpr uint32_t htile = get_compile_time_arg_val(16), counts_l1 = get_compile_time_arg_val(17);
    constexpr uint32_t table_l1 = get_compile_time_arg_val(18), idx_l1 = get_compile_time_arg_val(19);
    constexpr uint32_t RMAX = get_compile_time_arg_val(20), NEXP = get_compile_time_arg_val(21);
    constexpr uint32_t xrow = get_compile_time_arg_val(22), XW = get_compile_time_arg_val(23);
    constexpr uint32_t TB = get_compile_time_arg_val(24);
    constexpr auto xargs = TensorAccessorArgs<25>();
    constexpr auto iargs = TensorAccessorArgs<xargs.next_compile_time_args_offset()>();
    constexpr auto cargs = TensorAccessorArgs<iargs.next_compile_time_args_offset()>();
    constexpr auto targs = TensorAccessorArgs<cargs.next_compile_time_args_offset()>();
    constexpr uint32_t NR = 5, NCOL = 5, NOWN = 4, NH = NOWN * NCOL, GC = NR * NCOL, NCONS = GC - 1;
    constexpr uint32_t W = (XB - XA) * BK;  // this core's tiles of a row
    constexpr uint32_t ROWB = XB * BK * xtile, OFFB = XA * BK * xtile, WB = W * xtile;
    constexpr uint32_t GTRID = 15;
    auto Wd = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };

    const uint32_t g = get_arg_val<uint32_t>(0), nexp_g = get_arg_val<uint32_t>(1);
    uint32_t cx[NCOL], ry[NR];
    for (uint32_t i = 0; i < NCOL; ++i) {
        cx[i] = get_arg_val<uint32_t>(2 + i);
    }
    for (uint32_t i = 0; i < NR; ++i) {
        ry[i] = get_arg_val<uint32_t>(7 + i);
    }
    const auto xs = TensorAccessor(xargs, get_arg_val<uint32_t>(12), xrow);
    const auto is = TensorAccessor(iargs, get_arg_val<uint32_t>(13), RMAX * 32 * 4);
    const auto cs = TensorAccessor(cargs, get_arg_val<uint32_t>(14), NEXP * 4);
    const auto ts = TensorAccessor(targs, get_arg_val<uint32_t>(15), TB);
    volatile tt_l1_ptr uint32_t* st = Wd(get_arg_val<uint32_t>(16));
    st[0] = wall();

    volatile tt_l1_ptr uint32_t* counts = Wd(counts_l1);
    noc_async_read_page(0, cs, counts_l1 + 64);
    noc_async_read_page(g, ts, table_l1);
    noc_async_read_barrier();
    counts[0] = 1;
    volatile tt_l1_ptr uint32_t* order = Wd(table_l1) + 16;
    auto rows_of = [&](uint32_t n) { return (counts[16 + (order[n] & 0xFFFF)] + 31) / 32; };
    uint32_t total_rows = 0;
    for (uint32_t n = 0; n < nexp_g; ++n) {
        total_rows += rows_of(n);
    }

    // ---- QG: the gather (0: next row, 1: its 32 token ids in -> the token rows, at most XW in flight, 2: landed)
    uint32_t g_n = 0, g_r = 0, g_state = 0, g_i = 0, g_l1 = 0;
    auto qg = [&]() -> bool {
        if (g_state == 1) {
            if (g_i == 0) {
                if (!ncrisc_noc_read_with_transaction_id_flushed(noc_index, GTRID)) {
                    return false;
                }
                invalidate_l1_cache();
                cb_reserve_back(xrm_cb, W);
                g_l1 = get_write_ptr(xrm_cb);
            }
            volatile tt_l1_ptr uint32_t* idx = Wd(idx_l1);
            bool did = false;
            noc_async_read_set_trid(GTRID);
            while (g_i < 32 && NOC_MAX_TRANSACTION_ID_COUNT - noc_available_transactions(noc_index, GTRID) < XW) {
                noc_async_read(xs.get_noc_addr(idx[g_i]) + XA * BK * 64, g_l1, W * 64);
                g_l1 += W * 64;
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
            cb_push_back(xrm_cb, W);
            ++g_r;
            g_state = 0;
            return true;
        }
        while (g_n < nexp_g && g_r >= rows_of(g_n)) {
            ++g_n;
            g_r = 0;
        }
        if (g_n >= nexp_g || !cb_pages_reservable_at_back(xrm_cb, W)) {
            return false;
        }
        noc_async_read_set_trid(GTRID);
        noc_async_read(is.get_noc_addr(order[g_n] & 0xFFFF) + g_r * 32 * 4, idx_l1, 32 * 4);
        noc_async_read_set_trid(0);
        g_state = 1;
        return true;
    };

    // ---- the multicasts: x (owners) and h (all 25), one chain at a time
    McastGate mgate;
    const uint64_t owners = get_noc_multicast_addr(cx[0], ry[0], cx[NCOL - 1], ry[NOWN - 1], 0);
    const uint64_t all = get_noc_multicast_addr(cx[0], ry[0], cx[NCOL - 1], ry[NR - 1], 0);
    uint32_t m_x = 0, m_h = 0, h_chained = 0, h_done = 0, z_sent = 0;
    bool x_pop = false;  // (CB 8's front row multicast, its pop pending the chain's acknowledgement)
    uint32_t t_x = 0, t_h = 0, t_cr = 0, last = wall();
    auto settle = [&]() {
        if (mgate.ready(noc_index) && ncrisc_noc_nonposted_writes_sent(noc_index)) {  // (the data out of L1)
            h_done = h_chained;
            if (x_pop) {
                cb_pop_front(xst_cb, W);
                x_pop = false;
            }
        }
    };
    auto qm = [&]() -> bool {
        if (m_h >= total_rows || !mgate.ready(noc_index)) {
            return false;
        }
        const uint32_t s = m_h % NS;
        invalidate_l1_cache();
        for (uint32_t i = 0; i < NH; ++i) {
            if (*Wd(hflags + (s * NH + i) * 16) < m_h + 1) {
                return false;
            }
        }
        if (*Wd(hcnt + s * 16) < NCONS * (m_h / NS)) {
            return false;
        }
        const uint32_t a = wall();
        *Wd(scr + 2 * 16) = m_h + 1;
        const uint32_t slot = hring + s * KTD * htile;
        noc_async_writes_flushed();
        noc_async_write_multicast(slot, all | slot, KTD * htile, GC, WS_MC_LINKED);
        noc_async_write_multicast(scr + 2 * 16, all | (hcolf + s * NCOL * 16), 4, GC, false);
        mgate.issued(noc_index);
        h_chained = ++m_h;
        t_h += wall() - a;
        return true;
    };
    auto qz = [&]() -> bool {
        if (h_done <= z_sent) {
            return false;
        }
        for (uint32_t c = 0; c < NCOL; ++c) {
            for (uint32_t o = 0; o < NOWN; ++o) {
                noc_inline_dw_write(get_noc_addr(cx[c], ry[o], hcred), h_done);
            }
        }
        z_sent = h_done;
        return true;
    };
    bool cr_wait = false;
    auto qx = [&]() -> bool {
        if (m_x >= total_rows || x_pop || !mgate.ready(noc_index) || !cb_pages_available_at_front(xst_cb, W)) {
            return false;
        }
        const uint32_t s = m_x % NXR;
        invalidate_l1_cache();
        if (*Wd(xcnt + s * 16) < NH * (m_x / NXR)) {
            cr_wait = true;
            return false;
        }
        const uint32_t a = wall();
        *Wd(scr) = m_x + 1;
        noc_async_writes_flushed();
#ifdef FEED_KO  // (scratch, timing only: the x payload cut to 64 B)
        noc_async_write_multicast(get_read_ptr(xst_cb), owners | (xring + s * ROWB + OFFB), 64, NH, WS_MC_LINKED);
#else
        noc_async_write_multicast(get_read_ptr(xst_cb), owners | (xring + s * ROWB + OFFB), WB, NH, WS_MC_LINKED);
#endif
        noc_async_write_multicast(scr, owners | (xflags2 + s * 16), 4, NH, false);
        mgate.issued(noc_index);
        x_pop = true;
        ++m_x;
        t_x += wall() - a;
        return true;
    };

    while (true) {
        const uint32_t now = wall();
        t_cr += cr_wait ? now - last : 0;
        last = now;
        cr_wait = false;
        settle();
        bool any = qm();
        settle();
        any |= qz();
        any |= qx();
        any |= qg();
        if (!any && m_h >= total_rows && m_x >= total_rows && z_sent >= total_rows && !x_pop && g_n >= nexp_g &&
            g_state == 0) {
            break;
        }
    }
    noc_async_write_barrier();
    noc_async_read_barrier();
    st[1] = t_x;
    st[2] = t_h;
    st[3] = t_cr;
    st[4] = m_x;
    st[5] = m_h;
    st[63] = wall();
}
#endif
