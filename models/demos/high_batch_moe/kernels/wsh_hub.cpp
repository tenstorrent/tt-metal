// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// ws_expert shared expert, a cluster's x feeders (the rectangle's NF cores without weights; feeder 0, the hub, sits at
// NOC1's multicast start corner and also multicasts the h rows). Feeder f takes the cluster's row tiles i = f, f + NF,
// .. (cluster-local; row tile r = CL + NCL i). Built three times (one source per RISC, WSH_ROLE):
//   WSH_ROLE 0, BRISC (NOC0, DRAM reads): a row tile's 32 token rows (whole rows, H * 2 B each) into CB 7;
//   WSH_ROLE 1, compute: tilizes the row tile (KT tiles wide, CB 7 -> CB 8, x's format, fp32 DEST);
//   WSH_ROLE 2, NCRISC (NOC1): a non-blocking loop over (each multicast into every NOC1 sub-rectangle of the cluster's
//   rectangle: the hub's own with loopback, then the others; payload, then its flag as a 4-B multicast write through
//   the same command buffer, which lands after the payload). Wait for acknowledgments after both X and H.
//   A local flush can leave the previous multicast in flight when H starts (see BH-85 in mclink.hpp).
//     QA x: the row tile's NB blocks (s = NB i + b: BK tiles of CB 8) into slot s % NX of every rectangle core's x
//        ring + flag (s + 1), linked; block s waits until every cluster core has popped block s - NX (its word in
//        this feeder's XPROG: cores credit the feeder of the block that reuses the slot), and until block s - 2 has
//        landed here: the feeders' x multicasts go out in stream order, at most two in flight (several linked
//        multicasts in flight into one rectangle starve single calls);
//     QM h (the hub only): row q once every cluster core's h tiles of it landed in this core's h ring slot q % NS
//        (the slot's arrival count, + GC a use) -> the whole row (KTD tiles) into slot q % NS of every rectangle core
//        + flag (q + 1).
// Stamps (each role its words, wall-clock cycles): role 0: 0 start, 1 read waits, 2 CB 7 space waits, 3 end; role 1:
// 8 start, 9 input waits, 10 output space waits, 11 end; role 2: 16 start, 17 x multicasts (issue to sent), 18 h
// multicasts, 19 x blocks waiting for credits, 20 h rows waiting for arrivals, 21 end.
// Arguments: kernel_args.WSH_HUB_READ_CT / _RT (role 0), WSH_HUB_TILIZE_CT / _RT (role 1), WSH_HUB_MCAST_CT / _RT
// (role 2), WSH_HUB_HHUB_CT / _RT (role 3). RT:
//   role 0: XR_RT_X x addr, XR_RT_CL cluster CL, XR_RT_F f, XR_RT_NF NF, XR_RT_ROWS cluster rows, XR_RT_STAMPS stamps;
//   role 1: XT_RT_ROWS own rows, XT_RT_STAMPS stamps;
//   role 2: XM_RT_F f, XM_RT_NF NF, XM_RT_ROWS cluster rows, XM_RT_MX0 .. XM_RT_MY1 the hub's NOC1 multicast
//    sub-rectangle, XM_RT_NREC its cores, XM_RT_STAMPS stamps, XM_RT_HUB hub, XM_RT_NSUB sub-rectangles,
//    XM_RT_SUBS + 5 (i - 1) .. : sub-rectangle i's NOC1 corners and cores; then the start barrier's master
//    (NoC x | y << 8), whether this hub is it, and (the master) the member count and every member's NoC x | y << 8.
// Role 2 starts with the hub's state words zeroed (x and h flags, XPROG, h counts: their L1 is another program's
// between launches), then + 1 on the master's semaphore 2; the master waits for every member, then sets semaphore 3
// on each; all wait for it.
// CT:
//   role 0: XR_CT_KT KT, XR_CT_NCL NCL, XR_CT_XROW x row bytes, XR_CT_X_ACCESSOR TensorAccessorArgs(x);
//   role 1: XT_CT_KT KT;
//   role 2: XM_CT_BK BK, XM_CT_KTD KTD, XM_CT_NX NX, XM_CT_NS NS, XM_CT_GC GC, XM_CT_XRING xring, XM_CT_XFLAGS
//    xflags, XM_CT_XPROG xprog, XM_CT_HRING hring, XM_CT_HFLAGS hflags, XM_CT_HCNT hcnt, XM_CT_XTILE x tile bytes,
//    XM_CT_HTILE h tile bytes, XM_CT_KT KT.
#include <cstdint>
#if WSH_ROLE == 1
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp"
#else
#include "api/dataflow/dataflow_api.h"
#endif

constexpr uint32_t xrm_cb = tt::CBIndex::c_7, xst_cb = tt::CBIndex::c_8;

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

#if WSH_ROLE == 0
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(XR_CT_KT);
    constexpr uint32_t NCL = get_compile_time_arg_val(XR_CT_NCL);
    constexpr uint32_t xrow = get_compile_time_arg_val(XR_CT_XROW);
    constexpr auto xargs = TensorAccessorArgs<XR_CT_X_ACCESSOR>();
    const auto xs = TensorAccessor(xargs, get_arg_val<uint32_t>(XR_RT_X), xrow);
    const uint32_t CL = get_arg_val<uint32_t>(XR_RT_CL), f = get_arg_val<uint32_t>(XR_RT_F),
                   NF = get_arg_val<uint32_t>(XR_RT_NF);
    const uint32_t rows = get_arg_val<uint32_t>(XR_RT_ROWS);
    volatile tt_l1_ptr uint32_t* st =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(XR_RT_STAMPS));
    st[0] = wall();
    uint32_t t_rd = 0, t_sp = 0;
    for (uint32_t i = f; i < rows; i += NF) {
        const uint32_t r = CL + NCL * i;
        uint32_t a = wall();
        cb_reserve_back(xrm_cb, KT);
        t_sp += wall() - a;
        uint32_t l1 = get_write_ptr(xrm_cb);
        for (uint32_t j = 0; j < 32; ++j, l1 += xrow) {
            noc_async_read_page(r * 32 + j, xs, l1);
        }
        a = wall();
        noc_async_read_barrier();
        t_rd += wall() - a;
        cb_push_back(xrm_cb, KT);
    }
    st[1] = t_rd;
    st[2] = t_sp;
    st[3] = wall();
}
#elif WSH_ROLE == 1
void kernel_main() {
    constexpr uint32_t KT = get_compile_time_arg_val(XT_CT_KT);
    const uint32_t n = get_arg_val<uint32_t>(XT_RT_ROWS);
    volatile tt_l1_ptr uint32_t* st =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(XT_RT_STAMPS));
    UNPACK(st[8] = wall());
    compute_kernel_hw_startup(xrm_cb, xst_cb);
    DataflowBuffer xrm_dfb(xrm_cb), xst_dfb(xst_cb);
    uint32_t t_in = 0, t_out = 0;
    for (uint32_t b = 0; b < n; ++b) {
        uint32_t a = wall();
        cb_wait_front(xrm_cb, KT);
        t_in += wall() - a;
        a = wall();
        cb_reserve_back(xst_cb, KT);
        t_out += wall() - a;
        compute_kernel_lib::tilize<KT, xrm_cb, xst_cb>(xrm_dfb, xst_dfb, 1);
    }
    UNPACK(st[9] = t_in);
    PACK(st[10] = t_out);
    PACK(st[11] = wall());
}
#elif WSH_ROLE == 3
// The h hub (WSS_HHUB, a core of the rectangle without weights, BRISC, NOC0): the QM loop of role 2 on the other NoC,
// so the h rows and the x blocks leave from two multicasters. Row q once every cluster core's h tiles of it landed in
// this core's h ring slot q % NS -> the whole row into slot q % NS of every other rectangle core + flag (q + 1).
// Arguments (kernel_args.WSH_HUB_HHUB_CT / _RT): RT: HH_RT_ROWS rows, HH_RT_X0 .. HH_RT_Y1 the rectangle's NOC0
// multicast corners (start = the smaller), HH_RT_ND its other cores, HH_RT_STAMPS stamps, HH_RT_MASTER the start
// barrier's master. CT: HH_CT_KTD KTD, HH_CT_NS NS, HH_CT_GC GC, HH_CT_HRING hring, HH_CT_HFLAGS hflags, HH_CT_HCNT
// hcnt, HH_CT_HTILE h tile bytes.
// Stamps: 0 start, 1 h multicasts (issue to sent), 2 rows waiting for arrivals, 3 end.
void kernel_main() {
    constexpr uint32_t KTD = get_compile_time_arg_val(HH_CT_KTD);
    constexpr uint32_t NS = get_compile_time_arg_val(HH_CT_NS);
    constexpr uint32_t GC = get_compile_time_arg_val(HH_CT_GC);
    constexpr uint32_t hring = get_compile_time_arg_val(HH_CT_HRING);
    constexpr uint32_t hflags = get_compile_time_arg_val(HH_CT_HFLAGS);
    constexpr uint32_t hcnt = get_compile_time_arg_val(HH_CT_HCNT);
    constexpr uint32_t htile = get_compile_time_arg_val(HH_CT_HTILE);
    const uint32_t rows = get_arg_val<uint32_t>(HH_RT_ROWS);
    const uint32_t x0 = get_arg_val<uint32_t>(HH_RT_X0), y0 = get_arg_val<uint32_t>(HH_RT_Y0);
    const uint32_t x1 = get_arg_val<uint32_t>(HH_RT_X1), y1 = get_arg_val<uint32_t>(HH_RT_Y1);
    const uint32_t nd = get_arg_val<uint32_t>(HH_RT_ND);
    volatile tt_l1_ptr uint32_t* st =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(HH_RT_STAMPS));
    for (uint32_t i = 0; i < NS; ++i) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hflags + i * 16) = 0;
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hcnt + i * 16) = 0;
    }
    {
        const uint32_t mxy = get_arg_val<uint32_t>(HH_RT_MASTER);
        noc_semaphore_inc(get_noc_addr(mxy & 0xFF, mxy >> 8, get_semaphore(2)), 1);
        noc_async_atomic_barrier();
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
    }
    const uint32_t hscr_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* hscr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hscr_addr);
    st[0] = wall();
    uint32_t t_hm = 0, t_ar = 0;
    for (uint32_t q = 0; q < rows; ++q) {
        const uint32_t hs = q % NS;
        uint32_t a = wall();
        do {
            invalidate_l1_cache();
        } while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hcnt + hs * 16) < GC * (q / NS + 1));
        t_ar += wall() - a;
        a = wall();
        *hscr = q + 1;
        const uint32_t slot = hring + hs * KTD * htile;
        noc_async_write_multicast(slot, get_noc_multicast_addr(x0, y0, x1, y1, slot), KTD * htile, nd, true);
        noc_async_write_multicast(hscr_addr, get_noc_multicast_addr(x0, y0, x1, y1, hflags + hs * 16), 4, nd, false);
        noc_async_writes_flushed();
        t_hm += wall() - a;
    }
    noc_async_write_barrier();
    st[1] = t_hm;
    st[2] = t_ar;
    st[3] = wall();
}
#else
void kernel_main() {
    constexpr uint32_t BK = get_compile_time_arg_val(XM_CT_BK);
    constexpr uint32_t KTD = get_compile_time_arg_val(XM_CT_KTD);
    constexpr uint32_t NX = get_compile_time_arg_val(XM_CT_NX);
    constexpr uint32_t NS = get_compile_time_arg_val(XM_CT_NS);
    constexpr uint32_t GC = get_compile_time_arg_val(XM_CT_GC);
    constexpr uint32_t xring = get_compile_time_arg_val(XM_CT_XRING);
    constexpr uint32_t xflags = get_compile_time_arg_val(XM_CT_XFLAGS);
    constexpr uint32_t xprog = get_compile_time_arg_val(XM_CT_XPROG);
    constexpr uint32_t hring = get_compile_time_arg_val(XM_CT_HRING);
    constexpr uint32_t hflags = get_compile_time_arg_val(XM_CT_HFLAGS);
    constexpr uint32_t hcnt = get_compile_time_arg_val(XM_CT_HCNT);
    constexpr uint32_t xtile = get_compile_time_arg_val(XM_CT_XTILE);
    constexpr uint32_t htile = get_compile_time_arg_val(XM_CT_HTILE);
    constexpr uint32_t KT = get_compile_time_arg_val(XM_CT_KT);
    constexpr uint32_t NB = KT / BK;
    const uint32_t f = get_arg_val<uint32_t>(XM_RT_F), NF = get_arg_val<uint32_t>(XM_RT_NF),
                   rows = get_arg_val<uint32_t>(XM_RT_ROWS);
    const uint32_t mx0 = get_arg_val<uint32_t>(XM_RT_MX0), my0 = get_arg_val<uint32_t>(XM_RT_MY0);
    const uint32_t mx1 = get_arg_val<uint32_t>(XM_RT_MX1), my1 = get_arg_val<uint32_t>(XM_RT_MY1);
    const uint32_t nrec = get_arg_val<uint32_t>(XM_RT_NREC);
    const bool hub = get_arg_val<uint32_t>(XM_RT_HUB) != 0;
    const uint32_t nsub = get_arg_val<uint32_t>(XM_RT_NSUB);
    // the payload and its flag into every sub-rectangle (src_flag holds the flag's value)
    auto mcast = [&](uint32_t src, uint32_t dst, uint32_t bytes, uint32_t src_flag, uint32_t dst_flag) {
        noc_async_write_multicast_loopback_src(src, get_noc_multicast_addr(mx0, my0, mx1, my1, dst), bytes, nrec, true);
        noc_async_write_multicast_loopback_src(
            src_flag, get_noc_multicast_addr(mx0, my0, mx1, my1, dst_flag), 4, nrec, false);
        for (uint32_t i = 1; i < nsub; ++i) {
            const uint32_t a = XM_RT_SUBS + 5 * (i - 1);
            const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
            const uint32_t n = get_arg_val<uint32_t>(a + 4);
            noc_async_write_multicast(src, get_noc_multicast_addr(x0, y0, x1, y1, dst), bytes, n, true);
            noc_async_write_multicast(src_flag, get_noc_multicast_addr(x0, y0, x1, y1, dst_flag), 4, n, false);
        }
    };
    {  // the start: state words zeroed, then the barrier
        auto zero = [](uint32_t base, uint32_t n) {
            for (uint32_t i = 0; i < n; ++i) {
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16) = 0;
            }
        };
        zero(xflags, NX);
        zero(hflags, NS);
        zero(xprog, GC);
        zero(hcnt, NS);
        const uint32_t b0 = XM_RT_SUBS + 5 * (nsub - 1);
        const uint32_t mxy = get_arg_val<uint32_t>(b0), cnt = get_semaphore(2), go = get_semaphore(3);
        noc_semaphore_inc(get_noc_addr(mxy & 0xFF, mxy >> 8, cnt), 1);
        noc_async_atomic_barrier();
        if (get_arg_val<uint32_t>(b0 + 1)) {
            const uint32_t n = get_arg_val<uint32_t>(b0 + 2);
            noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt), n);
            for (uint32_t j = 0; j < n; ++j) {
                const uint32_t v = get_arg_val<uint32_t>(b0 + 3 + j);
                noc_inline_dw_write(get_noc_addr(v & 0xFF, v >> 8, go), 1);
            }
            noc_async_write_barrier();
        }
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go), 1);
    }
    const uint32_t xscr_addr = get_semaphore(0), hscr_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* xscr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xscr_addr);
    volatile tt_l1_ptr uint32_t* hscr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hscr_addr);
    auto word = [](uint32_t base, uint32_t i) {
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * 16);
    };
    volatile tt_l1_ptr uint32_t* st =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(XM_RT_STAMPS));
    st[16] = wall();
    uint32_t t_xm = 0, t_hm = 0, t_cr = 0, t_ar = 0, last = wall();
    bool cr_wait = false, ar_wait = false;
    uint32_t i = f, b = 0, q = hub ? 0 : rows;
    while (i < rows || q < rows) {
        const uint32_t now = wall();
        t_cr += cr_wait ? now - last : 0;
        t_ar += ar_wait ? now - last : 0;
        last = now;
        cr_wait = ar_wait = false;
        if (i < rows && cb_pages_available_at_front(xst_cb, KT)) {
            const uint32_t s = i * NB + b;
            invalidate_l1_cache();
            bool ok = s < 2 || word(xflags, (s - 2) % NX) >= s - 1;
            if (ok && s >= NX) {
                invalidate_l1_cache();
                for (uint32_t c = 0; c < GC && ok; ++c) {
                    ok = word(xprog, c) >= s - NX + 1;
                }
            }
            cr_wait = !ok;
            if (ok) {
                const uint32_t a = wall();
                const uint32_t xs = s % NX;
                *xscr = s + 1;
                mcast(
                    get_read_ptr(xst_cb) + b * BK * xtile,
                    xring + xs * BK * xtile,
                    BK * xtile,
                    xscr_addr,
                    xflags + xs * 16);
                noc_async_write_barrier();
                if (++b == NB) {
                    cb_pop_front(xst_cb, KT);
                    b = 0;
                    i += NF;
                }
                t_xm += wall() - a;
            }
        }
        if (q < rows) {
            const uint32_t hs = q % NS;
            invalidate_l1_cache();
            ar_wait = word(hcnt, hs) < GC * (q / NS + 1);
            if (!ar_wait) {
                const uint32_t a = wall();
                *hscr = q + 1;
                const uint32_t slot = hring + hs * KTD * htile;
                mcast(slot, slot, KTD * htile, hscr_addr, hflags + hs * 16);
                noc_async_write_barrier();
                ++q;
                t_hm += wall() - a;
            }
        }
    }
    noc_async_write_barrier();
    st[17] = t_xm;
    st[18] = t_hm;
    st[19] = t_cr;
    st[20] = t_ar;
    st[21] = wall();
}
#endif
