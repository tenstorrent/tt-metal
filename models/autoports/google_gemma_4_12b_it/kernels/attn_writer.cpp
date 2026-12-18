// SPDX-License-Identifier: Apache-2.0
// Attention stage, BRISC: H-core inputs and signalling, hub, Q rows to compute, partials to reducers, reducer
// bookkeeping and output tiles to the output cores of the M columns.
#include "attn_dm.hpp"

using namespace attn;

constexpr uint32_t HDT = get_compile_time_arg_val(CT_HDT);
constexpr uint32_t NQ = get_compile_time_arg_val(CT_NQ);
constexpr uint32_t G = get_compile_time_arg_val(CT_G);
constexpr uint32_t KB = get_compile_time_arg_val(CT_KB);
constexpr uint32_t NRT = get_compile_time_arg_val(CT_NRT);
constexpr bool SLIDING = get_compile_time_arg_val(CT_SLIDING) == 1;
constexpr uint32_t N = get_compile_time_arg_val(CT_N);
constexpr uint32_t NKVH = get_compile_time_arg_val(CT_NKVH);
constexpr uint32_t RPH = get_compile_time_arg_val(CT_RPH);
constexpr uint32_t TH = get_compile_time_arg_val(CT_TH);
constexpr uint32_t TB = TH * 64;  // bytes of one [TH, 32] bf16 tile (face 0: TH x 16, then face 1: TH x 16)
constexpr uint32_t HD = HDT * 32;
constexpr uint32_t HDTR = HDT / RPH;            // output tiles per reducer
constexpr uint32_t RBR = (HDTR + 2) * 64;       // partial row bytes per reducer: [O part | l (32) | m (32)] bf16
constexpr uint32_t RBF = (HDT + 2 * RPH) * 64;  // untilized partial row: RPH reducer rows back to back

static Plan P;
static Piece pcs[MAXP];

static uint16_t bf16_key(uint16_t v) { return (v & 0x8000) ? (uint16_t)~v : (uint16_t)(v | 0x8000); }
FORCE_INLINE uint32_t xy_of(uint32_t chunk_index) { return get_common_arg_val<uint32_t>(chunk_index); }

void kernel_main() {
    const uint32_t C = get_arg_val<uint32_t>(RA_C);
    const uint32_t hkind = get_arg_val<uint32_t>(RA_HKIND);
    const uint32_t red = get_arg_val<uint32_t>(RA_RED);
    const uint32_t B = get_arg_val<uint32_t>(RA_B);
    const uint32_t myxy = get_arg_val<uint32_t>(RA_MYXY);
    const uint32_t my_x = xy_x(myxy), my_y = xy_y(myxy);
    const uint32_t dbg = get_arg_val<uint32_t>(RA_DBG);
    const uint32_t nrect = get_arg_val<uint32_t>(RA_NRECT);
    stamp(dbg, DBG_W_START);
    if (dbg) {
        reinterpret_cast<volatile uint32_t*>(dbg)[15] = myxy;
    }

    cb_reserve_back(CB_WSCR, 1);
    const uint32_t scr = get_write_ptr(CB_WSCR);
    read_positions(get_arg_val<uint32_t>(RA_POS), scr);
    volatile int32_t* pos = reinterpret_cast<volatile int32_t*>(scr);
    P.init(
        pos,
        B,
        G,
        N,
        KB,
        SLIDING,
        get_compile_time_arg_val(CT_NPU),
        reinterpret_cast<const volatile uint32_t*>(get_common_arg_addr(N_XY)));

    // ---------------- H role ----------------
    if (ROLE_H && hkind != HK_NONE) {
        volatile uint32_t* sem_qkv = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_QKV));
        // static inputs first (independent of the M cores)
        if (hkind != HK_V) {
            // RoPE rows (cos | sin, fp32) of the 16 users -> row-major [32, 2*n_rot] (compute tilizes them)
            const uint32_t rp = get_arg_val<uint32_t>(RA_ROPE_PAGE);
            InterleavedAddrGen<true> gr{.bank_base_address = get_arg_val<uint32_t>(RA_ROPE), .page_size = rp};
            cb_reserve_back(CB_RSTG, 2 * NRT);
            const uint32_t stg = get_write_ptr(CB_RSTG);
            for (uint32_t b = 0; b < 16; ++b) {
                const uint32_t row = (b < B && pos[b] >= 0) ? (uint32_t)pos[b] : 0;  // inactive: any finite row
                noc_async_read(gr.get_noc_addr(row), stg + b * rp, rp);
            }
            zero_l1(stg + 16 * rp, 16 * rp);
            InterleavedAddrGen<true> gw{.bank_base_address = get_arg_val<uint32_t>(RA_NW), .page_size = BF_TILE};
            cb_reserve_back(CB_NW, HDT);
            const uint32_t wn = get_write_ptr(CB_NW);
            for (uint32_t dt = 0; dt < HDT; ++dt) {
                noc_async_read(gw.get_noc_addr(dt), wn + dt * BF_TILE, BF_TILE);
            }
            noc_async_read_barrier();
            cb_push_back(CB_RSTG, 2 * NRT);
            cb_push_back(CB_NW, HDT);
        }
        // raw head tiles land in CB_HX (2 KB slots, second KB zero) from the M cores
        noc_semaphore_wait_min(sem_qkv, HDT);
        stamp(dbg, DBG_W_HIN);
        if constexpr (TH < 16) {
            // [TH, 32] tile at the slot start -> rows 0..TH-1 of a 32x32 tile: face 1 moves to byte 512, its old
            // place (face 0 rows TH..2TH-1) is zeroed
            const uint32_t hin = get_arg_val<uint32_t>(RA_HIN);
            for (uint32_t dt = 0; dt < HDT; ++dt) {
                const uint32_t slot = hin + dt * BF_TILE;
                noc_async_read(get_noc_addr(slot + TH * 32), slot + 512, TH * 32);
            }
            noc_async_read_barrier();
            const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
            for (uint32_t dt = 0; dt < HDT; ++dt) {
                noc_async_read(z, hin + dt * BF_TILE + TH * 32, TH * 32);
            }
            noc_async_read_barrier();
        }
        cb_reserve_back(CB_HX, HDT);
        cb_push_back(CB_HX, HDT);
        if (hkind == HK_Q) {
            cb_wait_front(CB_QROWS, HDT);
        } else {
            if (hkind != HK_V) {
                cb_wait_front(CB_KOUT, HDT);
            }
            if (hkind != HK_K) {
                cb_wait_front(CB_VOUT, HDT);
            }
        }
        stamp(dbg, DBG_W_HOUT);
        const uint32_t hub = get_arg_val<uint32_t>(RA_HUB);
        const uint32_t qall = get_arg_val<uint32_t>(RA_QALL);
        if (hkind == HK_Q && qall) {  // this head's q rows of the B users -> the hub's gather buffer
            const uint32_t qrows = get_arg_val<uint32_t>(RA_QROWS);
            const uint32_t head = get_arg_val<uint32_t>(RA_HHEAD);
            for (uint32_t b = 0; b < B; ++b) {
                noc_async_write(
                    qrows + b * HD * 2, get_noc_addr(xy_x(hub), xy_y(hub), qall + (b * NQH + head) * HD * 2), HD * 2);
            }
            noc_async_write_barrier();
        }
        noc_semaphore_inc(get_noc_addr(xy_x(hub), xy_y(hub), get_semaphore(SEM_HUB)), 1);
    }
    // ---------------- hub: all H outputs ready -> one increment of SEM_H on every chunk core ----------------
    if (get_arg_val<uint32_t>(RA_ISHUB) != 0) {
        volatile uint32_t* sem_hub = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_HUB));
        noc_semaphore_wait_min(sem_hub, NQH + NKVH);
        const uint32_t qall = get_arg_val<uint32_t>(RA_QALL);
        if (qall) {
            mcast_data_rects(qall, B * NQH * HD * 2, nrect, RA_RECTS, my_x, my_y);
            noc_async_write_barrier();
        }
        mcast_inc_rects(get_semaphore(SEM_H), nrect, RA_RECTS, my_x, my_y);
        stamp(dbg, 7);
    }

    // ---------------- chunk role: Q rows in, partials out ----------------
    const uint32_t np = core_pieces(P, C, pcs, MAXP);
    if (np > 0) {
        volatile uint32_t* sem_h = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_H));
        const uint32_t qrows = get_arg_val<uint32_t>(RA_QROWS);
        const uint32_t ostk = get_arg_val<uint32_t>(RA_OSTK);
        const uint32_t qb = get_arg_val<uint32_t>(RA_QB);
        const uint32_t rb = get_arg_val<uint32_t>(RA_RB);
        const uint32_t sem_part = get_semaphore(SEM_PART);
        noc_semaphore_wait_min(sem_h, 1);
        stamp(dbg, DBG_W_Q);
        for (uint32_t i = 0; i <= np; ++i) {
            if (i < np) {
                const Piece& p = pcs[i];
                cb_reserve_back(CB_QRM, HDT);
                const uint32_t wq = get_write_ptr(CB_QRM);
                if (i == 0) {
                    zero_l1(wq + NQ * HD * 2, (32 - NQ) * HD * 2);
                }
                const uint32_t qall = get_arg_val<uint32_t>(RA_QALL);
                if (qall) {  // multicast by the hub into local L1
                    noc_async_read(get_noc_addr(qall + (p.b * NQH + p.g * NQ) * HD * 2), wq, NQ * HD * 2);
                } else {
                    // rotate the start head by core so the chunk cores do not all hit the same H core at once
                    for (uint32_t j = 0; j < NQ; ++j) {
                        const uint32_t hl = (j + C) % NQ;
                        const uint32_t hc = xy_of(qb + p.g * NQ + hl);
                        noc_async_read(
                            get_noc_addr(xy_x(hc), xy_y(hc), qrows + p.b * HD * 2), wq + hl * HD * 2, HD * 2);
                    }
                }
                noc_async_read_barrier();
                if (i == 0) {
                    stamp(dbg, 13);
                }
                cb_push_back(CB_QRM, HDT);
            }
            if (i > 0) {
                const Piece& p = pcs[i - 1];
                cb_wait_front(CB_ORM, HDT + 2 * RPH);
                const uint32_t rd = get_read_ptr(CB_ORM);
                for (uint32_t hl = 0; hl < NQ; ++hl) {
                    for (uint32_t part = 0; part < RPH; ++part) {
                        const uint32_t rc = xy_of(rb + (p.g * NQ + hl) * RPH + part);
                        noc_async_write(
                            rd + hl * RBF + part * RBR, get_noc_addr(xy_x(rc), xy_y(rc), ostk + p.slot * RBR), RBR);
                    }
                }
                noc_async_write_barrier();
                for (uint32_t r = 0; r < NQ * RPH; ++r) {
                    const uint32_t rc = xy_of(rb + p.g * NQ * RPH + r);
                    noc_semaphore_inc(get_noc_addr(xy_x(rc), xy_y(rc), sem_part), 1);
                }
                cb_pop_front(CB_ORM, HDT + 2 * RPH);
            }
        }
        stamp(dbg, DBG_W_PART);
    }

    // ---------------- reducer role ----------------
    if (ROLE_R && red != NONE) {
        const uint32_t head = red / RPH, part = red % RPH;
        const uint32_t g = head / NQ;
        const uint32_t ptot = P.total_pieces(g);
        const uint32_t nblk = ptot ? (ptot + 31) / 32 : 1;
        const uint32_t ostk = get_arg_val<uint32_t>(RA_OSTK);
        volatile uint32_t* sem_part = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_PART));
        // stack rows past the last partial are never written: zero them (L1 holds arbitrary data, and a NaN there
        // would survive the zero weight in the matmul). Users without partials get a zero Sel row: L = 0, out = 0.
        if (nblk * 32 > ptot) {
            zero_l1(ostk + ptot * RBR, (nblk * 32 - ptot) * RBR);
        }
        cb_reserve_back(CB_MREF, nblk);
        cb_reserve_back(CB_SEL, nblk);
        const uint32_t wm = get_write_ptr(CB_MREF), wsel = get_write_ptr(CB_SEL);
        zero_l1(wm, nblk * BF_TILE);
        zero_l1(wsel, nblk * BF_TILE);
        noc_semaphore_wait_min(sem_part, ptot);
        stamp(dbg, DBG_W_RIN);
        volatile uint16_t* mref = reinterpret_cast<volatile uint16_t*>(wm);
        volatile uint16_t* sel = reinterpret_cast<volatile uint16_t*>(wsel);
        auto tidx = [](uint32_t r, uint32_t c) -> uint32_t {  // element index in a 32x32 tile
            return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
        };
        auto mptr = [&](uint32_t i) -> volatile uint16_t* {
            return reinterpret_cast<volatile uint16_t*>(ostk + i * RBR + (HDTR + 1) * 64);
        };
        for (uint32_t b = 0; b < 16; ++b) {
            const uint32_t n = P.npieces(b, g);
            if (n == 0) {
                continue;
            }
            const uint32_t s0 = P.slot_base(b, g);
            uint16_t best = *mptr(s0);
            for (uint32_t i = s0 + 1; i < s0 + n; ++i) {
                const uint16_t v = *mptr(i);
                if (bf16_key(v) > bf16_key(best)) {
                    best = v;
                }
            }
            for (uint32_t i = s0; i < s0 + n; ++i) {
                mref[(i >> 5) * 1024 + tidx(i & 31, 0)] = best;
                sel[(i >> 5) * 1024 + tidx(b, i & 31)] = 0x3F80;
            }
        }
        cb_push_back(CB_MREF, nblk);
        cb_push_back(CB_SEL, nblk);
        cb_reserve_back(CB_OSTK, nblk * (HDTR + 2));
        cb_push_back(CB_OSTK, nblk * (HDTR + 2));

        // output tiles: rows 0..15 (first 1 KB) of each tile, staged contiguously, written to the output core of
        // each M column that owns this head (it multicasts its heads down the column)
        const uint32_t attn = get_arg_val<uint32_t>(RA_ATTN);
        cb_reserve_back(CB_OSTG, HDTR);
        const uint32_t stg = get_write_ptr(CB_OSTG);
        cb_wait_front(CB_ROUT, HDTR);
        stamp(dbg, 11);
        const uint32_t rd = get_read_ptr(CB_ROUT);
        for (uint32_t dt = 0; dt < HDTR; ++dt) {  // rows 0..TH-1 of faces 0 and 1 -> one [TH, 32] tile
            noc_async_read(get_noc_addr(rd + dt * BF_TILE), stg + dt * TB, TH * 32);
            noc_async_read(get_noc_addr(rd + dt * BF_TILE + 512), stg + dt * TB + TH * 32, TH * 32);
        }
        noc_async_read_barrier();
        cb_pop_front(CB_ROUT, HDTR);
        const uint32_t per_col = get_arg_val<uint32_t>(RA_NOUT) & 0xFF;
        const uint32_t ncol = get_arg_val<uint32_t>(RA_NOUT) >> 8;
        const uint32_t dst = attn + (head * HDT + part * HDTR) * TB;
        // never before this layer's q/k/v arrived: with no active user there are no partials, and the zero output
        // must not reach the M cores' buffer (or SEM_ATTN) while they are still in an earlier stage
        noc_semaphore_wait_min(reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_H)), 1);
        const uint32_t oidx = head / (NQH / per_col);
        for (uint32_t c = 0; c < ncol; ++c) {
            const uint32_t oc = get_arg_val<uint32_t>(RA_OUTS + c * per_col + oidx);
            noc_async_write(stg, get_noc_addr(xy_x(oc), xy_y(oc), dst), HDTR * TB);
        }
        noc_async_write_barrier();
        stamp(dbg, 12);
        for (uint32_t c = 0; c < ncol; ++c) {
            const uint32_t oc = get_arg_val<uint32_t>(RA_OUTS + c * per_col + oidx);
            noc_semaphore_inc(get_noc_addr(xy_x(oc), xy_y(oc), get_semaphore(SEM_OUT)), 1);
        }
        stamp(dbg, DBG_W_ROUT);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
