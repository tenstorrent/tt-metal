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
constexpr bool OF32 = get_compile_time_arg_val(CT_OF32) == 1;
constexpr uint32_t EB = OF32 ? 4 : 2;                // bytes per partial-row element
constexpr uint32_t RBR = (HDTR + 2) * 32 * EB;       // partial row bytes per reducer: [O part | l (32) | m (32)]
constexpr uint32_t RBF = (HDT + 2 * RPH) * 32 * EB;  // untilized partial row: RPH reducer rows back to back

static Plan P;
static Piece pcs[MAXP];

static uint32_t f32_key(uint32_t v) { return (v & 0x80000000u) ? ~v : (v | 0x80000000u); }  // order of fp32 bits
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
        get_compile_time_arg_val(CT_PSMIN),
#ifdef ATTN_WEIGHTS
        reinterpret_cast<const volatile uint32_t*>(get_common_arg_addr(N_XY)),
        get_compile_time_arg_val(CT_TAPER),
        get_compile_time_arg_val(CT_PS2));
#else
        nullptr,
        get_compile_time_arg_val(CT_TAPER),
        get_compile_time_arg_val(CT_PS2));
#endif

    constexpr uint32_t RB = get_compile_time_arg_val(CT_RB);
    constexpr uint32_t RBS = get_compile_time_arg_val(CT_RBS);
    constexpr uint32_t NRED = NQH * RPH;
    const uint32_t cnt = get_arg_val<uint32_t>(RA_CNT);
    if (ROLE_R && red != NONE) {
        // arrival counters start at zero before the hub lets any chunk core send (it waits for every reducer)
        volatile uint32_t* cn = reinterpret_cast<volatile uint32_t*>(cnt);
        for (uint32_t b = 0; b <= BMAX; ++b) {  // word BMAX: ring blocks this reducer has freed
            cn[b] = 0;
        }
        const uint32_t hub = get_arg_val<uint32_t>(RA_HUB);
        noc_semaphore_inc(get_noc_addr(xy_x(hub), xy_y(hub), get_semaphore(SEM_HUB)), 1);
    }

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
        noc_semaphore_wait_min(sem_hub, NQH + NKVH + NRED);
        const uint32_t qall = get_arg_val<uint32_t>(RA_QALL);
        if (qall) {
            mcast_data_rects(qall, B * NQH * HD * 2, nrect, RA_RECTS, my_x, my_y);
            noc_async_write_barrier();
        }
        mcast_inc_rects(get_semaphore(SEM_H), nrect, RA_RECTS, my_x, my_y);
        stamp(dbg, 7);
    }

    // ---------------- reducer: helpers (its blocks are taken between this core's chunk pieces) ----------------
    // Blocks in order: wait for all pieces of the block's users, Mref of each user = max m over all its pieces, then
    // the block (rows, Mref column, Sel) to compute; once compute has consumed it, free its ring slot (counter).
    // Schedule (deadlock free): before this core sends a piece that needs ring blocks [0, nd) freed, it has handed
    // compute every block < nd (P.blocks_before, the same schedule the reader gives compute: those blocks right after
    // the previous piece).
    const bool is_red = ROLE_R && red != NONE;
    const uint32_t ostk = get_arg_val<uint32_t>(RA_OSTK);
    volatile uint32_t* cn = reinterpret_cast<volatile uint32_t*>(cnt);
    uint32_t red_next = 0, red_pushed = 0, red_freed = 0;
    bool red_first = true;
    uint16_t mref_of[BMAX];
    uint32_t mref_done = 0;                               // bit b: Mref of user b known
    auto tidx = [](uint32_t r, uint32_t c) -> uint32_t {  // element index in a 32x32 tile
        return ((r >> 4) * 2 + (c >> 4)) * 256 + (r & 15) * 16 + (c & 15);
    };
    auto ring_row = [&](uint32_t srow) -> uint32_t { return ((srow / 32) % RB) * 32 + (srow & 31); };
    auto mval = [&](uint32_t row) -> uint32_t {  // m of a stack row, as fp32 bits
        const uint32_t a = ostk + row * RBR + (HDTR + 1) * 32 * EB;
        return OF32 ? *reinterpret_cast<volatile uint32_t*>(a)
                    : (uint32_t)*reinterpret_cast<volatile uint16_t*>(a) << 16;
    };
    auto push_block = [&](uint32_t k) {
        cb_reserve_back(CB_MREF, 1);
        cb_reserve_back(CB_SEL, 1);
        const uint32_t wm = get_write_ptr(CB_MREF), wsel = get_write_ptr(CB_SEL);
        zero_l1(wm, BF_TILE);
        zero_l1(wsel, BF_TILE);
        volatile uint16_t* mref = reinterpret_cast<volatile uint16_t*>(wm);
        volatile uint16_t* sel = reinterpret_cast<volatile uint16_t*>(wsel);
        uint32_t used = 0;  // bit r: row r of the block holds a piece
        for (uint32_t b = 0; b < BMAX; ++b) {
            if (P.npc[b] == 0 || P.first_block(b) > k || P.last_block(b) < k) {
                continue;
            }
            const uint32_t n = P.npieces(b);
            if (!(mref_done & (1u << b))) {
                while (cn[b] < n) {
                    invalidate_l1_cache();
                }
                if (red_first) {
                    stamp(dbg, DBG_W_RIN);
                    red_first = false;
                }
                uint32_t best = mval(ring_row(P.row(b, 0)));
                for (uint32_t i = 1; i < n; ++i) {
                    const uint32_t v = mval(ring_row(P.row(b, i)));
                    if (f32_key(v) > f32_key(best)) {
                        best = v;
                    }
                }
                mref_of[b] = (uint16_t)(best >> 16);  // bf16 Mref (any fixed reference per user works)
                mref_done |= 1u << b;
            }
            const uint32_t r0 = P.row(b, 0), r1 = P.row(b, n - 1);
            const uint32_t a0 = r0 > k * 32 ? r0 - k * 32 : 0, a1 = r1 < k * 32 + 31 ? r1 - k * 32 : 31;
            for (uint32_t r = a0; r <= a1; ++r) {
                mref[tidx(r, 0)] = mref_of[b];
                sel[tidx(b, r)] = 0x3F80;
                used |= 1u << r;
            }
        }
        const uint32_t base = (k % RB) * 32;
        for (uint32_t r = 0; r < 32; ++r) {  // rows of no piece: finite (zero), weight 0
            if (!(used & (1u << r))) {
                uint32_t e = r;
                while (e + 1 < 32 && !(used & (1u << (e + 1)))) {
                    ++e;
                }
                zero_l1(ostk + (base + r) * RBR, (e - r + 1) * RBR);
                r = e;
            }
        }
        cb_push_back(CB_MREF, 1);
        cb_push_back(CB_SEL, 1);
        cb_reserve_back(CB_OSTK, HDTR + 2);
        cb_push_back(CB_OSTK, HDTR + 2);
        ++red_pushed;
    };
    // only blocks whose slot a later block reuses are freed (blocks < nblk - RBS)
    const uint32_t nfree = P.nblk > RBS ? P.nblk - RBS : 0;
    auto free_pushed = [&]() {
        const uint32_t upto = red_pushed < nfree ? red_pushed : nfree;
        if (upto > red_freed) {
            cb_reserve_back(CB_OSTK, RB * (HDTR + 2));  // compute has tilized every pushed block
            red_freed = upto;
            cn[BMAX] = upto;  // chunk cores poll it (wait_freed)
        }
    };
    // EAGER: a block is ready once every user with rows in it has all its pieces
    auto block_ready = [&](uint32_t k) -> bool {
        invalidate_l1_cache();
        for (uint32_t b = 0; b < BMAX; ++b) {
            if (P.npc[b] != 0 && P.first_block(b) <= k && k <= P.last_block(b) && cn[b] < P.npieces(b)) {
                return false;
            }
        }
        return true;
    };
    auto token = [&](uint32_t v) {
        cb_reserve_back(CB_RTOK, 1);
        *reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_RTOK)) = v;
        cb_push_back(CB_RTOK, 1);
    };
    // the blocks the schedule needs before piece nd, then every further ready block; one token per block, then 0
    auto push_blocks_eager = [&](uint32_t nd) {
        const uint32_t e = nd < P.nblk ? nd : P.nblk;
        for (; red_next < P.nblk; ++red_next) {
            if (red_next >= e) {
                if (!block_ready(red_next)) {
                    break;
                }
                // ready: its rows are all in, so no chunk core waits on a free this batch would give
            } else {
                free_pushed();  // this block's users may need blocks pushed earlier in this batch
            }
            push_block(red_next);
            token(1);
        }
        token(0);  // freed at the next free_pushed (after the next piece's rows arrive from compute)
    };
    auto push_blocks_before = [&](uint32_t nd) {
        const uint32_t e = nd < P.nblk ? nd : P.nblk;
        for (; red_next < e; ++red_next) {
            free_pushed();  // this block's users may need blocks pushed earlier in this batch
            push_block(red_next);
        }
    };

    // ---------------- chunk role: Q rows in, partials out ----------------
    constexpr bool DYN = get_compile_time_arg_val(CT_DYN) >= 1;
    const uint32_t np = DYN ? 0 : core_pieces(P, C, pcs, MAXP, get_compile_time_arg_val(CT_SNAKE) == 1);
    // DYN: pieces arrive from the reader's claims (CB_WPC); pcs is a ring indexed by piece count
    uint32_t ngot = 0;
    bool got_all = false;
    auto have = [&](uint32_t i) -> bool {
        if constexpr (!DYN) {
            return i < np;
        }
        while (!got_all && ngot <= i) {
            cb_wait_front(CB_WPC, 1);
            volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(get_read_ptr(CB_WPC));
            if (v[0]) {
                Piece& p = pcs[ngot % MAXP];
                p.b = v[1];
                p.g = v[2];
                p.i = v[3];
                p.k0 = v[4];
                p.k1 = v[5];
                ++ngot;
            } else {
                got_all = true;
            }
            cb_pop_front(CB_WPC, 1);
        }
        return i < ngot;
    };
    if (have(0)) {
        volatile uint32_t* sem_h = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_H));
        const uint32_t qrows = get_arg_val<uint32_t>(RA_QROWS);
        const uint32_t qb = get_arg_val<uint32_t>(RA_QB);
        const uint32_t rb = get_arg_val<uint32_t>(RA_RB);
        // ring credit: every reducer of group g has freed >= nd blocks. Polled from each reducer's own counter (a
        // per-reducer count; a summed semaphore could be satisfied by fast reducers while a slow one still holds the
        // slot). Reducers zero it before the hub, and so before SEM_H.
        uint32_t conf[16] = {0};
        auto wait_freed = [&](uint32_t g, uint32_t nd) {
            if (conf[g] >= nd) {
                return;
            }
            constexpr uint32_t NR = NQ * RPH, BATCH = 32;
            const uint32_t scr = cnt + 128;  // BATCH x 16 B
            uint32_t mn_all = 0xFFFFFFFFu;
            for (uint32_t r0 = 0; r0 < NR; r0 += BATCH) {
                const uint32_t nr = NR - r0 < BATCH ? NR - r0 : BATCH;
                uint32_t mn;
                do {
                    for (uint32_t r = 0; r < nr; ++r) {
                        const uint32_t rc = xy_of(rb + g * NR + r0 + r);
                        noc_async_read(get_noc_addr(xy_x(rc), xy_y(rc), cnt + BMAX * 4), scr + r * 16, 4);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    mn = 0xFFFFFFFFu;
                    for (uint32_t r = 0; r < nr; ++r) {
                        const uint32_t v = *reinterpret_cast<volatile uint32_t*>(scr + r * 16);
                        mn = v < mn ? v : mn;
                    }
                } while (mn < nd);
                mn_all = mn < mn_all ? mn : mn_all;
            }
            conf[g] = mn_all;
        };
        noc_semaphore_wait_min(sem_h, 1);
        stamp(dbg, DBG_W_Q);
        for (uint32_t i = 0; i == 0 || have(i - 1); ++i) {
            const bool cur = have(i);
            if (cur) {
                const Piece& p = pcs[i % MAXP];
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
                const Piece& p = pcs[(i - 1) % MAXP];
                if constexpr (!OF32) {
                    cb_wait_front(CB_ORM, HDT + 2 * RPH);
                }
                if (is_red) {
                    free_pushed();
                }
                // its ring slot must have been freed by every reducer
                const uint32_t nd = P.need(p.b, p.i, RBS);
                if (nd > 0) {
                    wait_freed(p.g, nd);
                }
                const uint32_t row = ring_row(P.row(p.b, p.i));
                if constexpr (OF32) {  // rows come one reducer part (W tiles) at a time
                    for (uint32_t part = 0; part < RPH; ++part) {
                        cb_wait_front(CB_ORM, HDTR + 2);
                        const uint32_t rd = get_read_ptr(CB_ORM);
                        for (uint32_t hl = 0; hl < NQ; ++hl) {
                            const uint32_t rc = xy_of(rb + (p.g * NQ + hl) * RPH + part);
                            noc_async_write(rd + hl * RBR, get_noc_addr(xy_x(rc), xy_y(rc), ostk + row * RBR), RBR);
                        }
                        noc_async_write_barrier();
                        cb_pop_front(CB_ORM, HDTR + 2);
                    }
                } else {
                    const uint32_t rd = get_read_ptr(CB_ORM);
                    for (uint32_t hl = 0; hl < NQ; ++hl) {
                        for (uint32_t part = 0; part < RPH; ++part) {
                            const uint32_t rc = xy_of(rb + (p.g * NQ + hl) * RPH + part);
                            noc_async_write(
                                rd + hl * RBF + part * RBR, get_noc_addr(xy_x(rc), xy_y(rc), ostk + row * RBR), RBR);
                        }
                    }
                    noc_async_write_barrier();
                }
                for (uint32_t r = 0; r < NQ * RPH; ++r) {
                    const uint32_t rc = xy_of(rb + p.g * NQ * RPH + r);
                    noc_semaphore_inc(get_noc_addr(xy_x(rc), xy_y(rc), cnt + p.b * 4), 1);
                }
                if constexpr (!OF32) {
                    cb_pop_front(CB_ORM, HDT + 2 * RPH);
                }
            }
            if (cur && is_red) {  // compute takes these after piece i
                const Piece& p = pcs[i % MAXP];
                if (get_compile_time_arg_val(CT_EAGER) == 1 && have(i + 1)) {
                    push_blocks_eager(P.need(p.b, p.i, RBS));
                } else {
                    push_blocks_before(P.need(p.b, p.i, RBS));
                }
            }
            if (!cur) {
                break;
            }
        }
        stamp(dbg, DBG_W_PART);
    }

    // ---------------- reducer role: the remaining users, then the output ----------------
    if (is_red) {
        const uint32_t head = red / RPH, part = red % RPH;
        push_blocks_before(P.nblk);
        free_pushed();
        if (P.nblk == 0) {  // no active user: one zero block (zero output)
            zero_l1(ostk, 32 * RBR);
            cb_reserve_back(CB_MREF, 1);
            cb_reserve_back(CB_SEL, 1);
            zero_l1(get_write_ptr(CB_MREF), BF_TILE);
            zero_l1(get_write_ptr(CB_SEL), BF_TILE);
            cb_push_back(CB_MREF, 1);
            cb_push_back(CB_SEL, 1);
            cb_reserve_back(CB_OSTK, HDTR + 2);
            cb_push_back(CB_OSTK, HDTR + 2);
            stamp(dbg, DBG_W_RIN);
        }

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
    stamp(dbg, 30);  // writer end (27 holds the chunk count)
}
