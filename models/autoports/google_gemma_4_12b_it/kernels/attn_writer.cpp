// SPDX-License-Identifier: Apache-2.0
// Attention stage, BRISC: H-core staging and signalling, Q rows to compute, partials to reducers, reducer
// bookkeeping and output to the M cores.
#include "attn_dm.hpp"

using namespace attn;

constexpr uint32_t HDT = get_compile_time_arg_val(CT_HDT);
constexpr uint32_t NQ = get_compile_time_arg_val(CT_NQ);
constexpr uint32_t G = get_compile_time_arg_val(CT_G);
constexpr uint32_t KB = get_compile_time_arg_val(CT_KB);
constexpr uint32_t NRT = get_compile_time_arg_val(CT_NRT);
constexpr bool SLIDING = get_compile_time_arg_val(CT_SLIDING) == 1;
constexpr uint32_t N = get_compile_time_arg_val(CT_N);
constexpr uint32_t PMAX = get_compile_time_arg_val(CT_PMAX);
constexpr uint32_t NKVH = get_compile_time_arg_val(CT_NKVH);
constexpr uint32_t HD = HDT * 32;
constexpr uint32_t RB = (HD + 64) * 2;  // partial row bytes: [O (HD) | l row (32) | m row (32)] bf16

static Plan P;
static Piece pcs[MAXP];

static uint16_t bf16_key(uint16_t v) { return (v & 0x8000) ? (uint16_t)~v : (uint16_t)(v | 0x8000); }

void kernel_main() {
    const uint32_t C = get_arg_val<uint32_t>(RA_C);
    const uint32_t hkind = get_arg_val<uint32_t>(RA_HKIND);
    const uint32_t rhead = get_arg_val<uint32_t>(RA_RHEAD);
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
    P.init(pos, B, G, N, KB, SLIDING);

    // ---------------- H role ----------------
    if (ROLE_H && hkind != HK_NONE) {
        volatile uint32_t* sem_qkv = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_QKV));
        // static inputs first (independent of the M cores)
        const bool rope = hkind != HK_V;
        if (rope) {
            const uint32_t rp = get_arg_val<uint32_t>(RA_ROPE_PAGE);
            InterleavedAddrGen<true> gc{.bank_base_address = get_arg_val<uint32_t>(RA_COS), .page_size = rp};
            InterleavedAddrGen<true> gs{.bank_base_address = get_arg_val<uint32_t>(RA_SIN), .page_size = rp};
            cb_reserve_back(CB_COS, NRT);
            cb_reserve_back(CB_SIN, NRT);
            const uint32_t wc = get_write_ptr(CB_COS), ws = get_write_ptr(CB_SIN);
            for (uint32_t t = 0; t < NRT; ++t) {  // rows 16..31 (faces 2, 3)
                zero_l1(wc + t * 4096 + 2048, 2048);
                zero_l1(ws + t * 4096 + 2048, 2048);
            }
            // fp32 32x32 tiles: face f at f*1024, row b at b*64; rows of inactive users are zeroed
            for (uint32_t b = 0; b < 16; ++b) {
                for (uint32_t t = 0; t < NRT; ++t) {
                    for (uint32_t f = 0; f < 2; ++f) {
                        const uint32_t off = t * 4096 + f * 1024 + b * 64;
                        if (b < B && pos[b] >= 0) {
                            const uint32_t src = (t * 32 + f * 16) * 4;
                            noc_async_read(gc.get_noc_addr((uint32_t)pos[b], src), wc + off, 64);
                            noc_async_read(gs.get_noc_addr((uint32_t)pos[b], src), ws + off, 64);
                        } else {
                            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), wc + off, 64);
                            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), ws + off, 64);
                        }
                    }
                }
            }
            InterleavedAddrGen<true> gw{.bank_base_address = get_arg_val<uint32_t>(RA_NW), .page_size = BF_TILE};
            cb_reserve_back(CB_NW, HDT);
            const uint32_t wn = get_write_ptr(CB_NW);
            for (uint32_t dt = 0; dt < HDT; ++dt) {
                noc_async_read(gw.get_noc_addr(dt), wn + dt * BF_TILE, BF_TILE);
            }
            noc_async_read_barrier();
            cb_push_back(CB_COS, NRT);
            cb_push_back(CB_SIN, NRT);
            cb_push_back(CB_NW, HDT);
        }
        // raw head tiles land in CB_HX (2 KB slots, second KB zero) from the M cores
        noc_semaphore_wait_min(sem_qkv, HDT);
        stamp(dbg, DBG_W_HIN);
        cb_reserve_back(CB_HX, HDT);
        cb_push_back(CB_HX, HDT);
        // results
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
        noc_semaphore_inc(get_noc_addr(xy_x(hub), xy_y(hub), get_semaphore(SEM_HUB)), 1);
    }
    const bool is_hub = get_arg_val<uint32_t>(RA_ISHUB) != 0;
    if (is_hub) {
        volatile uint32_t* sem_hub = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_HUB));
        noc_semaphore_wait_min(sem_hub, NQH + NKVH);
        mcast_inc_rects(get_semaphore(SEM_H), nrect, RA_RECTS, my_x, my_y);
        stamp(dbg, 7);
    }

    // ---------------- chunk role: Q rows in, partials out ----------------
    const uint32_t np = core_pieces(P, C, pcs, MAXP);
    if (np > 0) {
        volatile uint32_t* sem_q = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_H));
        const uint32_t qrows = get_arg_val<uint32_t>(RA_QROWS);
        const uint32_t ostk = get_arg_val<uint32_t>(RA_OSTK);
        const uint32_t sem_part = get_semaphore(SEM_PART);
        noc_semaphore_wait_min(sem_q, 1);
        stamp(dbg, DBG_W_Q);
        for (uint32_t i = 0; i <= np; ++i) {
            if (i < np) {
                const Piece& p = pcs[i];
                cb_reserve_back(CB_QRM, HDT);
                const uint32_t wq = get_write_ptr(CB_QRM);
                if (i == 0) {
                    zero_l1(wq + NQ * HD * 2, (32 - NQ) * HD * 2);
                }
                for (uint32_t hl = 0; hl < NQ; ++hl) {
                    const uint32_t hc = get_arg_val<uint32_t>(RA_QH + p.g * NQ + hl);
                    noc_async_read(get_noc_addr(xy_x(hc), xy_y(hc), qrows + p.b * HD * 2), wq + hl * HD * 2, HD * 2);
                }
                noc_async_read_barrier();
                cb_push_back(CB_QRM, HDT);
            }
            if (i > 0) {
                const Piece& p = pcs[i - 1];
                cb_wait_front(CB_ORM, HDT + 2);
                const uint32_t rd = get_read_ptr(CB_ORM);
                for (uint32_t hl = 0; hl < NQ; ++hl) {
                    const uint32_t rc = get_arg_val<uint32_t>(RA_RED + p.g * NQ + hl);
                    noc_async_write(rd + hl * RB, get_noc_addr(xy_x(rc), xy_y(rc), ostk + p.slot * RB), RB);
                }
                noc_async_write_barrier();
                for (uint32_t hl = 0; hl < NQ; ++hl) {
                    const uint32_t rc = get_arg_val<uint32_t>(RA_RED + p.g * NQ + hl);
                    noc_semaphore_inc(get_noc_addr(xy_x(rc), xy_y(rc), sem_part), 1);
                }
                cb_pop_front(CB_ORM, HDT + 2);
            }
        }
        stamp(dbg, DBG_W_PART);
    }

    // ---------------- reducer role ----------------
    if (ROLE_R && rhead != NONE) {
        const uint32_t g = rhead / NQ;
        const uint32_t ptot = P.total_pieces(g);
        const uint32_t nblk = (ptot + 1 + 31) / 32;
        const uint32_t ostk = get_arg_val<uint32_t>(RA_OSTK);
        volatile uint32_t* sem_part = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_PART));
        noc_semaphore_wait_min(sem_part, ptot);
        stamp(dbg, DBG_W_RIN);
        cb_reserve_back(CB_MREF, nblk);
        cb_reserve_back(CB_SEL, nblk);
        const uint32_t wm = get_write_ptr(CB_MREF), wsel = get_write_ptr(CB_SEL);
        zero_l1(wm, nblk * BF_TILE);
        zero_l1(wsel, nblk * BF_TILE);
        volatile uint16_t* mref = reinterpret_cast<volatile uint16_t*>(wm);
        volatile uint16_t* sel = reinterpret_cast<volatile uint16_t*>(wsel);
        auto tidx = [](uint32_t r, uint32_t c) -> uint32_t {  // element index in a 32x32 tile
            return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
        };
        auto mptr = [&](uint32_t i) -> volatile uint16_t* {
            return reinterpret_cast<volatile uint16_t*>(ostk + i * RB + (HD + 32) * 2);
        };
        uint32_t has = 0;
        for (uint32_t b = 0; b < 16; ++b) {
            const uint32_t n = P.npieces(b, g);
            if (n == 0) {
                continue;
            }
            has |= 1u << b;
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
        // dummy slot ptot: O = 0, l = 1, m = 0; it stands in for rows without partials
        zero_l1(ostk + ptot * RB, RB);
        *reinterpret_cast<volatile uint16_t*>(ostk + ptot * RB + HD * 2) = 0x3F80;
        for (uint32_t r = 0; r < 32; ++r) {
            if (!(r < 16 && (has >> r) & 1)) {
                sel[(ptot >> 5) * 1024 + tidx(r, ptot & 31)] = 0x3F80;
            }
        }
        // unused rows: m = 0 (Mref is 0) so exp() stays finite; their Sel column is 0
        for (uint32_t i = ptot + 1; i < nblk * 32; ++i) {
            *mptr(i) = 0;
        }
        cb_push_back(CB_MREF, nblk);
        cb_push_back(CB_SEL, nblk);
        cb_reserve_back(CB_OSTK, nblk * (HDT + 2));
        cb_push_back(CB_OSTK, nblk * (HDT + 2));

        // output tiles: rows 0..15 (first 1 KB) of each tile, staged contiguously, one multicast per M column
        const uint32_t attn = get_arg_val<uint32_t>(RA_ATTN);
        const uint32_t nm = get_arg_val<uint32_t>(RA_NMRECT);
        cb_reserve_back(CB_OSTG, HDT);
        const uint32_t stg = get_write_ptr(CB_OSTG);
        for (uint32_t dt = 0; dt < HDT; ++dt) {
            cb_wait_front(CB_ROUT, 1);
            if (dt == 0) {
                stamp(dbg, 11);
            }
            noc_async_read(get_noc_addr(get_read_ptr(CB_ROUT)), stg + dt * 1024, 1024);
            noc_async_read_barrier();
            cb_pop_front(CB_ROUT, 1);
        }
        const uint32_t dst = attn + rhead * HDT * 1024;
        for (uint32_t r = 0; r < nm; ++r) {
            const uint32_t a = RA_MRECTS + 4 * r;
            const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
            noc_async_write_multicast(stg, mc_addr(x0, y0, x1, y1, dst), HDT * 1024, (x1 - x0 + 1) * (y1 - y0 + 1));
        }
        noc_async_write_barrier();
        stamp(dbg, 12);
        const uint32_t hub = get_arg_val<uint32_t>(RA_HUB);
        noc_semaphore_inc(get_noc_addr(xy_x(hub), xy_y(hub), get_semaphore(SEM_OUT)), 1);
        stamp(dbg, DBG_W_ROUT);
    }
    if (is_hub) {
        // all output tiles landed: SEM_ATTN += 16 on every core of the M columns
        volatile uint32_t* sem_out = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_OUT));
        noc_semaphore_wait_min(sem_out, NQH);
        const uint32_t nm = get_arg_val<uint32_t>(RA_NMRECT);
        const uint32_t sem_attn = get_semaphore(SEM_ATTN);
        for (uint32_t r = 0; r < nm; ++r) {
            const uint32_t a = RA_MRECTS + 4 * r;
            const uint32_t x0 = get_arg_val<uint32_t>(a), y0 = get_arg_val<uint32_t>(a + 1);
            const uint32_t x1 = get_arg_val<uint32_t>(a + 2), y1 = get_arg_val<uint32_t>(a + 3);
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, sem_attn), NQH, (x1 - x0 + 1) * (y1 - y0 + 1));
        }
        stamp(dbg, 13);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
