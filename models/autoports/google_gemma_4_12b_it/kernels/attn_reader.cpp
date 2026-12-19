// SPDX-License-Identifier: Apache-2.0
// Attention stage, NCRISC: plan for compute, constant tiles, K/V chunks from the paged cache (with the new row
// patched in and written back by the core that owns the segment's last chunk), masks.
#include "attn_dm.hpp"

using namespace attn;

constexpr uint32_t HDT = get_compile_time_arg_val(CT_HDT);
constexpr uint32_t NQ = get_compile_time_arg_val(CT_NQ);
constexpr uint32_t G = get_compile_time_arg_val(CT_G);
constexpr uint32_t KB = get_compile_time_arg_val(CT_KB);
constexpr uint32_t BST = get_compile_time_arg_val(CT_BST);
constexpr bool SLIDING = get_compile_time_arg_val(CT_SLIDING) == 1;
constexpr uint32_t N = get_compile_time_arg_val(CT_N);
constexpr uint32_t NKVH = get_compile_time_arg_val(CT_NKVH);
constexpr uint32_t RPH = get_compile_time_arg_val(CT_RPH);
constexpr uint32_t CT = KB * HDT;  // tiles per chunk (K or V)
// compute takes CGRP chunks per step: a piece's last group is padded to CGRP chunks of CB space (the K / V depth is a
// multiple of CGRP, attn_stage.py), so no group wraps the CB end
constexpr uint32_t CGRP = get_compile_time_arg_val(CT_CGRP);
constexpr bool KV_BF16 = get_compile_time_arg_val(CT_KVBF) == 1;
constexpr uint32_t KV_TILE = KV_BF16 ? 2048 : 1088;  // K/V cache tile (bf16 or bfp8_b 32x32)
constexpr uint32_t VOFF = 16 * KV_TILE;              // V tiles in the kvp buffer

// scratch layout (CB_RSCR, 8 KB): [0,128) positions, [256, 256+1088) page-table window, [2048, ...) patch bytes
constexpr uint32_t PT_WIN = 256;  // entries
constexpr uint32_t TR_MISC = 3;   // read transaction id of page-table, mask and patch reads (chunks use 1 and 2)

static Plan P;
static Piece pcs[MAXP];

void kernel_main() {
    const uint32_t C = get_arg_val<uint32_t>(RA_C);
    const uint32_t red = get_arg_val<uint32_t>(RA_RED);
    const uint32_t B = get_arg_val<uint32_t>(RA_B);
    const uint32_t dbg = get_arg_val<uint32_t>(RA_DBG);
    stamp(dbg, DBG_R_START);

    cb_reserve_back(CB_RSCR, 1);
    const uint32_t scr = get_write_ptr(CB_RSCR);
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
#ifdef ATTN_STOP_ON
        reinterpret_cast<const volatile uint32_t*>(get_common_arg_addr(N_XY + 2 + N)),
        get_compile_time_arg_val(CT_TAPER),
        get_compile_time_arg_val(CT_PS2));
#else
        reinterpret_cast<const volatile uint32_t*>(get_common_arg_addr(N_XY + 1)),
        get_compile_time_arg_val(CT_TAPER),
        get_compile_time_arg_val(CT_PS2));
#endif
#else
        nullptr,
        get_compile_time_arg_val(CT_TAPER),
        get_compile_time_arg_val(CT_PS2));
#endif
    constexpr bool DYN = get_compile_time_arg_val(CT_DYN) >= 1;
    // 2 (test only): the DYN hand-over to compute and writer, but each core takes its static pieces (no claims)
    constexpr bool FAKE = get_compile_time_arg_val(CT_DYN) == 2;
    const uint32_t np = DYN ? 0 : core_pieces(P, C, pcs, MAXP, get_compile_time_arg_val(CT_SNAKE) == 1);
    const uint32_t np_fake = FAKE ? core_pieces(P, C, pcs, MAXP, get_compile_time_arg_val(CT_SNAKE) == 1) : 0;

    // plan for compute
    cb_reserve_back(CB_PLAN, 1);
    volatile uint32_t* pl = reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_PLAN));
    pl[PL_NPIECES] = DYN ? 0xFFFFFFFFu : np;
    if (red != NONE) {
        pl[PL_NBLK] = P.nblk ? P.nblk : 1;
    } else {
        pl[PL_NBLK] = 0;
    }
    uint32_t next_blk = 0;
    for (uint32_t i = 0; i < np && !DYN; ++i) {
        const Piece& p = pcs[i];
        pl[PL_PIECES + PL_W * i] = p.k1 - p.k0;
        pl[PL_PIECES + PL_W * i + 1] = (p.k0 == 0 && P.mask_first(p.b)) ? 1 : 0;
        pl[PL_PIECES + PL_W * i + 2] = (p.k1 == P.nch[p.b] && P.mask_last(p.b)) ? 1 : 0;
        // reducer blocks compute takes after this piece (the writer's schedule, see attn_writer.cpp)
        pl[PL_PIECES + PL_W * i + 3] =
            red != NONE ? P.blocks_before(P.need(p.b, p.i, get_compile_time_arg_val(CT_RBS)), next_blk) : 0;
    }
    cb_push_back(CB_PLAN, 1);

    // constant tiles: reduce scaler (1.0 in row 0 of every face) and zeros
    cb_reserve_back(CB_SCAL, 1);
    {
        const uint32_t w = get_write_ptr(CB_SCAL);
        zero_l1(w, BF_TILE);
        volatile uint16_t* s = reinterpret_cast<volatile uint16_t*>(w);
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t c = 0; c < 16; ++c) {
                s[f * 256 + c] = 0x3F80;
            }
        }
    }
    cb_push_back(CB_SCAL, 1);
    cb_reserve_back(CB_ZERO, 1);
    const uint32_t zero_tile = get_write_ptr(CB_ZERO);
    zero_l1(zero_tile, BF_TILE);
    cb_push_back(CB_ZERO, 1);
    if (ROLE_H && get_arg_val<uint32_t>(RA_HKIND) != HK_NONE) {
        // H reduce scaler 1/hd
        cb_reserve_back(CB_HSC, 1);
        const uint32_t w = get_write_ptr(CB_HSC);
        zero_l1(w, BF_TILE);
        volatile uint16_t* s = reinterpret_cast<volatile uint16_t*>(w);
        const uint16_t v = HDT == 8 ? 0x3B80 : 0x3B00;  // 1/256, 1/512
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t c = 0; c < 16; ++c) {
                s[f * 256 + c] = v;
            }
        }
        cb_push_back(CB_HSC, 1);
    }
    uint32_t nchk = 0;
    for (uint32_t i = 0; i < np; ++i) {
        nchk += pcs[i].k1 - pcs[i].k0;
    }
    // DYN: claim piece numbers from the hub's counter (all readers, in claim order); each claim is passed to compute
    // and the writer, a failed one as the end marker. pcs is then a ring indexed by claim count.
    uint32_t nclaimed = 0;
    bool claims_done = false;
    const uint32_t ret = scr + 192;                              // fetch-add return word
    const uint32_t cxy = get_common_arg_val<uint32_t>(N_XY);     // core of the claim counter
    const uint64_t claim_addr = get_noc_addr(xy_x(cxy), xy_y(cxy), get_semaphore(SEM_FREE));
    const uint32_t my_co = (uint32_t)(get_noc_addr(ret) >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;  // this core
    // Late stop (common args: factor x256, then one eligibility flag per plan core; 0 = off). An eligible core (a
    // slow-reading location) skips its next claim when its own time per piece exceeds factor x the time the others
    // need for the pieces left plus half an average piece: near the end a slow core taking a full piece would finish
    // last. Cores not eligible never stop, so every piece is still claimed. Who computes a piece never changes its
    // result (piece boundaries and stack rows depend on position only).
#ifdef ATTN_STOP_ON
    const uint32_t stop_f = get_common_arg_val<uint32_t>(N_XY + 1);
    const bool stop_ok = stop_f != 0 && C < N && get_common_arg_val<uint32_t>(N_XY + 2 + C) != 0;
#else
    constexpr uint32_t stop_f = 0;
    constexpr bool stop_ok = false;
#endif
    const uint32_t peek = scr + 224;  // counter value read without claiming
    auto wall = []() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const uint32_t t_start = stop_ok ? wall() : 0;
    uint32_t t_first = 0;
    auto stop_now = [&]() -> bool {
        if (!stop_ok || nclaimed == 0) {
            return false;
        }
        noc_async_read_set_trid(TR_MISC);
        noc_async_read(claim_addr, peek, 4);
        noc_async_read_barrier_with_trid(TR_MISC);
        invalidate_l1_cache();
        const uint32_t seen = *reinterpret_cast<volatile uint32_t*>(peek);
        if (seen >= P.ntot) {
            return true;  // nothing left: no claim needed
        }
        const uint32_t now = wall();
        const uint64_t elapsed = now - t_start, mine = now - t_first;
        if (seen == 0 || elapsed == 0) {
            return false;
        }
        // stop iff mine/nclaimed > f/256 * (left * elapsed / seen) + (N * elapsed / seen) / 2
        const uint64_t left = P.ntot - seen;
        return mine * seen * 512 > (uint64_t)nclaimed * elapsed * (2 * left * stop_f + 256 * N);
    };
    auto have_piece = [&](uint32_t i) -> bool {  // piece i of this core exists (claims it if needed)
        if constexpr (!DYN) {
            return i < np;
        }
        while (!claims_done && nclaimed <= i) {
            uint32_t n = 0xFFFFFFFFu;
            if constexpr (FAKE) {
                const bool ok = nclaimed < np_fake;
                Piece p = ok ? pcs[nclaimed] : Piece{};
                if (ok) {
                    nchk += p.k1 - p.k0;
                }
                cb_reserve_back(CB_PIECE, 1);
                volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_PIECE));
                w[0] = ok ? p.k1 - p.k0 : 0;
                w[1] = ok && p.k0 == 0 && P.mask_first(p.b) ? 1 : 0;
                w[2] = ok && p.k1 == P.nch[p.b] && P.mask_last(p.b) ? 1 : 0;
                w[3] = ok && red != NONE ? P.blocks_before(P.need(p.b, p.i, get_compile_time_arg_val(CT_RBS)), next_blk)
                                         : 0;
                cb_push_back(CB_PIECE, 1);
                cb_reserve_back(CB_WPC, 1);
                volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_WPC));
                v[0] = ok ? 1 : 0;
                v[1] = p.b;
                v[2] = p.g;
                v[3] = p.i;
                v[4] = p.k0;
                v[5] = p.k1;
                cb_push_back(CB_WPC, 1);
                if (ok) {
                    ++nclaimed;
                } else {
                    claims_done = true;
                }
                continue;
            }
            if (P.ntot && !stop_now()) {
                if (stop_ok && nclaimed == 0) {
                    t_first = wall();
                }
                // The old value returns to (NOC_RET_ADDR_COORDINATE, NOC_RET_ADDR_LO) of the atomic command buffer.
                // The library sets only LO and assumes the coordinate is this core's, but a kernel that used this
                // buffer for writes (dynamic NOC mode aliases it) leaves a remote destination there. Set both, and
                // restore both after: the registers persist past this kernel, and later atomics on this core
                // (other programs' semaphore increments) would otherwise return their old values into this word.
                while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
                }
                const uint32_t saved_lo = NOC_CMD_BUF_READ_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO);
                const uint32_t saved_mid = NOC_CMD_BUF_READ_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_MID);
                const uint32_t saved_co = NOC_CMD_BUF_READ_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_COORDINATE);
                NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_MID, 0);
                NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_COORDINATE, my_co);
                noc_fast_atomic_increment<noc_mode, true>(
                    noc_index, write_at_cmd_buf, claim_addr, NOC_UNICAST_WRITE_VC, 1, 31, false, false, ret);
                noc_async_atomic_barrier();
                while (!noc_cmd_buf_ready(noc_index, write_at_cmd_buf)) {
                }
                NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_LO, saved_lo);
                NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_MID, saved_mid);
                NOC_CMD_BUF_WRITE_REG(noc_index, write_at_cmd_buf, NOC_RET_ADDR_COORDINATE, saved_co);
                invalidate_l1_cache();
                n = *reinterpret_cast<volatile uint32_t*>(ret);
            }
            const bool ok = n < P.ntot;
            Piece p{};
            if (ok) {
                p = piece_of(P, n);
                pcs[nclaimed % MAXP] = p;
                nchk += p.k1 - p.k0;
            }
            cb_reserve_back(CB_PIECE, 1);
            volatile uint32_t* w = reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_PIECE));
            w[0] = ok ? p.k1 - p.k0 : 0;
            w[1] = ok && p.k0 == 0 && P.mask_first(p.b) ? 1 : 0;
            w[2] = ok && p.k1 == P.nch[p.b] && P.mask_last(p.b) ? 1 : 0;
            w[3] =
                ok && red != NONE ? P.blocks_before(P.need(p.b, p.i, get_compile_time_arg_val(CT_RBS)), next_blk) : 0;
            cb_push_back(CB_PIECE, 1);
            cb_reserve_back(CB_WPC, 1);
            volatile uint32_t* v = reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_WPC));
            v[0] = ok ? 1 : 0;
            v[1] = p.b;
            v[2] = p.g;
            v[3] = p.i;
            v[4] = p.k0;
            v[5] = p.k1;
            cb_push_back(CB_WPC, 1);
            if (ok) {
                ++nclaimed;
            } else {
                claims_done = true;
            }
        }
        return i < nclaimed;
    };
    if (!have_piece(0)) {
        if (dbg) {
            reinterpret_cast<volatile uint32_t*>(dbg)[27] = 0;
        }
        stamp(dbg, DBG_R_END);
        return;
    }
    const uint64_t zero_noc = get_noc_addr(zero_tile);
    cb_reserve_back(CB_NEG, 1);
    const uint32_t neg_tile = get_write_ptr(CB_NEG);
    {
        zero_l1(neg_tile, BF_TILE);
        volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(neg_tile);
        for (uint32_t w = 0; w < 256; ++w) {
            t[w] = 0xFF7FFF7Fu;  // faces 0, 1 (rows 0..15): -max bf16
        }
    }
    const uint64_t neg_noc = get_noc_addr(neg_tile);

    InterleavedAddrGen<true> kc{.bank_base_address = get_arg_val<uint32_t>(RA_KC), .page_size = KV_TILE};
    InterleavedAddrGen<true> vc{.bank_base_address = get_arg_val<uint32_t>(RA_VC), .page_size = KV_TILE};
    const uint32_t pt_page = get_arg_val<uint32_t>(RA_PT_PAGE);
    InterleavedAddrGen<true> ptg{.bank_base_address = get_arg_val<uint32_t>(RA_PT), .page_size = pt_page};
    const uint32_t kvp = get_arg_val<uint32_t>(RA_KVP);
    volatile uint32_t* sem_h = reinterpret_cast<volatile uint32_t*>(get_semaphore(SEM_H));

    const uint32_t ptw = scr + 256;   // page-table window (64 B aligned)
    const uint32_t pat = scr + 2048;  // patch bytes: per tile 64 B (K) then same for V
    uint32_t win_b = NONE, win0 = 0;  // window holds entries [win0, win0 + PT_WIN) of user win_b
    auto pt_lookup = [&](uint32_t b, uint32_t e) -> uint32_t {
        if (b != win_b || e < win0 || e >= win0 + PT_WIN) {
            win_b = b;
            win0 = e & ~15u;  // 64 B aligned
            uint32_t nbytes = pt_page - win0 * 4;
            nbytes = nbytes < PT_WIN * 4 ? nbytes : PT_WIN * 4;
            noc_async_read_set_trid(TR_MISC);
            noc_async_read(ptg.get_noc_addr(b, win0 * 4), ptw, (nbytes + 63) & ~63u);
            noc_async_read_barrier_with_trid(TR_MISC);
        }
        return reinterpret_cast<volatile uint32_t*>(ptw)[e - win0];
    };

    // Two chunks in flight: the reads of chunk n are issued (transaction id 1 or 2) before chunk n-1 is completed
    // (its reads waited for, mask built, new row patched in) and pushed. K/V buffers hold 3 chunks.
    struct Pend {
        uint32_t b, g, T0, wk, wv, trid, pad;  // pad: CB tiles after this chunk (a piece's last group)
        bool masked, last;
        uint32_t tid[KB];
    };
    Pend pend;
    bool have = false;
    auto next_slot = [](uint32_t cb, uint32_t ptr, uint32_t pad) -> uint32_t {
        uint32_t nx = ptr + (CT + pad) * KV_TILE;
        if (nx >= get_local_cb_interface(cb).fifo_limit) {
            nx -= get_local_cb_interface(cb).fifo_size;
        }
        return nx;
    };
    auto complete = [&](const Pend& c) {
        const uint32_t b = c.b, g = c.g, T0 = c.T0;
        const uint32_t t1 = P.t0[b] + P.nt[b] - 1;
        const uint32_t lo = P.lo[b], ps = (uint32_t)P.pos[b];
        if (c.masked) {
            // per tile row: all valid -> copy of the zero tile, none valid -> copy of the -max tile, else built
            cb_reserve_back(CB_MASK, KB);
            const uint32_t wm = get_write_ptr(CB_MASK);
            noc_async_read_set_trid(TR_MISC);
            for (uint32_t j = 0; j < KB; ++j) {
                const uint32_t tok0 = (T0 + j) * 32;
                if (tok0 >= lo && tok0 + 31 <= ps) {
                    noc_async_read(zero_noc, wm + j * BF_TILE, BF_TILE);
                } else if (tok0 > ps || tok0 + 31 < lo) {
                    noc_async_read(neg_noc, wm + j * BF_TILE, BF_TILE);
                } else {
                    uint32_t row[16];  // 32 bf16 of one tile row: words 0..7 face 0, 8..15 face 1
                    for (uint32_t cc = 0; cc < 32; cc += 2) {
                        const uint32_t t = tok0 + cc;
                        const uint32_t v0 = (t >= lo && t <= ps) ? 0 : 0xFF7F;
                        const uint32_t v1 = (t + 1 >= lo && t + 1 <= ps) ? 0 : 0xFF7F;
                        row[cc >> 1] = v0 | (v1 << 16);
                    }
                    // rows 0..15 only (q rows >= 16 are padding and never used)
                    volatile uint32_t* t = reinterpret_cast<volatile uint32_t*>(wm + j * BF_TILE);
                    for (uint32_t r = 0; r < 16; ++r) {
                        for (uint32_t q = 0; q < 8; ++q) {
                            t[r * 8 + q] = row[q];
                            t[128 + r * 8 + q] = row[8 + q];
                        }
                    }
                }
            }
            noc_async_read_barrier_with_trid(TR_MISC);
        }
        noc_async_read_barrier_with_trid(c.trid);
        if (c.last) {
            // patch row pos%32 of tile row t1 with the new K/V row of user b (packed bfp8 on the H cores); the
            // write-back to DRAM completes later (flushed before this slot is refilled and at the end)
            noc_semaphore_wait_min(sem_h, 1);
            stamp(dbg, DBG_R_KV);
            const uint32_t hk = get_common_arg_val<uint32_t>(get_arg_val<uint32_t>(RA_KB) + (SLIDING ? g : 0));
            const uint32_t hv = get_common_arg_val<uint32_t>(get_arg_val<uint32_t>(RA_VB) + (SLIDING ? g : 0));
            noc_async_read_set_trid(TR_MISC);
            const uint32_t jl = t1 - T0, rr = ps & 31;
            if constexpr (KV_BF16) {
                // bf16: row b of the H core's tile (faces 0 and 1, 32 B each) straight into row rr of the cached tile
                for (uint32_t kv = 0; kv < 2; ++kv) {
                    const uint32_t hc = kv ? hv : hk;
                    const uint32_t wbase = kv ? c.wv : c.wk;
                    for (uint32_t dt = 0; dt < HDT; ++dt) {
                        const uint32_t src = kvp + (kv ? VOFF : 0) + dt * KV_TILE;
                        const uint32_t tile = wbase + (jl * HDT + dt) * KV_TILE;
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t F = (rr >> 4) * 2 + f;
                            noc_async_read(
                                get_noc_addr(xy_x(hc), xy_y(hc), src + f * 512 + b * 32),
                                tile + F * 512 + (rr & 15) * 32,
                                32);
                        }
                    }
                }
                noc_async_read_barrier_with_trid(TR_MISC);
                stamp(dbg, 25);
            } else {
                for (uint32_t kv = 0; kv < 2; ++kv) {
                    const uint32_t hc = kv ? hv : hk;
                    for (uint32_t dt = 0; dt < HDT; ++dt) {
                        const uint32_t src = kvp + (kv ? VOFF : 0) + dt * KV_TILE;
                        const uint32_t d = pat + (kv * HDT + dt) * 64;
                        noc_async_read(get_noc_addr(xy_x(hc), xy_y(hc), src), d, 32);
                        noc_async_read(get_noc_addr(xy_x(hc), xy_y(hc), src + 64 + b * 16), d + 32, 16);
                        noc_async_read(get_noc_addr(xy_x(hc), xy_y(hc), src + 64 + 256 + b * 16), d + 48, 16);
                    }
                }
                noc_async_read_barrier_with_trid(TR_MISC);
                stamp(dbg, 25);
                for (uint32_t kv = 0; kv < 2; ++kv) {
                    const uint32_t wbase = kv ? c.wv : c.wk;
                    for (uint32_t dt = 0; dt < HDT; ++dt) {
                        const uint32_t tile = wbase + (jl * HDT + dt) * KV_TILE;
                        const uint32_t sp = pat + (kv * HDT + dt) * 64;
                        volatile uint8_t* exps = reinterpret_cast<volatile uint8_t*>(sp);
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t F = (rr >> 4) * 2 + f;
                            reinterpret_cast<volatile uint8_t*>(tile)[F * 16 + (rr & 15)] = exps[f * 16 + b];
                            volatile uint32_t* dm =
                                reinterpret_cast<volatile uint32_t*>(tile + 64 + F * 256 + (rr & 15) * 16);
                            volatile uint32_t* sm = reinterpret_cast<volatile uint32_t*>(sp + 32 + f * 16);
                            dm[0] = sm[0];
                            dm[1] = sm[1];
                            dm[2] = sm[2];
                            dm[3] = sm[3];
                        }
                    }
                }
            }
            for (uint32_t kv = 0; kv < 2; ++kv) {
                const uint32_t wbase = kv ? c.wv : c.wk;
                const auto& gen = kv ? vc : kc;
                for (uint32_t dt = 0; dt < HDT; ++dt) {
                    noc_async_write(wbase + (jl * HDT + dt) * KV_TILE, gen.get_noc_addr(c.tid[jl] + dt), KV_TILE);
                }
            }
            stamp(dbg, 26);
        }
        if (c.pad) {
            cb_reserve_back(CB_K, CT + c.pad);
            cb_reserve_back(CB_V, CT + c.pad);
        }
        cb_push_back(CB_K, CT + c.pad);
        cb_push_back(CB_V, CT + c.pad);
        if (c.masked) {
            cb_push_back(CB_MASK, KB);
        }
    };

    uint32_t trid = 1;
    for (uint32_t i = 0; have_piece(i); ++i) {
        const Piece p = pcs[i % MAXP];
        const uint32_t b = p.b, g = p.g;
        const uint32_t t0 = P.t0[b], t1 = t0 + P.nt[b] - 1;
        for (uint32_t k = p.k0; k < p.k1; ++k) {
            Pend c;
            c.b = b;
            c.g = g;
            c.T0 = t0 + k * KB;
            c.last = k == P.nch[b] - 1;
            c.masked = (k == 0 && P.mask_first(b)) || (c.last && P.mask_last(b));
            c.trid = trid;
            c.pad = k + 1 == p.k1 ? ((CGRP - (p.k1 - p.k0) % CGRP) % CGRP) * CT : 0;
            for (uint32_t j = 0; j < KB; ++j) {
                const uint32_t T = (c.T0 + j) <= t1 ? c.T0 + j : t1;
                const uint32_t blk = pt_lookup(b, T / BST);
                c.tid[j] = blk * (G * HDT * BST) + g * HDT * BST + (T % BST) * HDT;  // block: [G, BST*32, HD]
            }
            cb_reserve_back(CB_K, have ? 2 * CT + pend.pad : CT);
            cb_reserve_back(CB_V, have ? 2 * CT + pend.pad : CT);
            c.wk = have ? next_slot(CB_K, get_write_ptr(CB_K), pend.pad) : get_write_ptr(CB_K);
            c.wv = have ? next_slot(CB_V, get_write_ptr(CB_V), pend.pad) : get_write_ptr(CB_V);
            noc_async_writes_flushed();  // a patched tile being written back may sit in the slot refilled here
            noc_async_read_set_trid(trid);
            for (uint32_t j = 0; j < KB; ++j) {
                for (uint32_t dt = 0; dt < HDT; ++dt) {
                    noc_async_read(kc.get_noc_addr(c.tid[j] + dt), c.wk + (j * HDT + dt) * KV_TILE, KV_TILE);
                }
            }
            for (uint32_t j = 0; j < KB; ++j) {
                for (uint32_t dt = 0; dt < HDT; ++dt) {
                    noc_async_read(vc.get_noc_addr(c.tid[j] + dt), c.wv + (j * HDT + dt) * KV_TILE, KV_TILE);
                }
            }
            if (have) {
                complete(pend);
            }
            pend = c;
            have = true;
            trid = 3 - trid;
        }
    }
    if (have) {
        complete(pend);
    }
    if (dbg) {
        reinterpret_cast<volatile uint32_t*>(dbg)[27] = nchk;
    }
    noc_async_read_set_trid(0);
    noc_async_write_barrier();
    stamp(dbg, DBG_R_END);
}
