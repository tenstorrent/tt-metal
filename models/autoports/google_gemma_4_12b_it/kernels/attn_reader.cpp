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

// scratch layout (CB_RSCR, 8 KB): [0,128) positions, [256, 256+1088) page-table window, [2048, ...) patch bytes
constexpr uint32_t PT_WIN = 256;  // entries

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
    P.init(pos, B, G, N, KB, SLIDING);
    const uint32_t np = core_pieces(P, C, pcs, MAXP);

    // plan for compute
    cb_reserve_back(CB_PLAN, 1);
    volatile uint32_t* pl = reinterpret_cast<volatile uint32_t*>(get_write_ptr(CB_PLAN));
    pl[PL_NPIECES] = np;
    pl[PL_NBLK] = red != NONE ? (P.total_pieces(red / RPH / NQ) + 1 + 31) / 32 : 0;
    for (uint32_t i = 0; i < np; ++i) {
        const Piece& p = pcs[i];
        pl[PL_PIECES + 3 * i] = p.k1 - p.k0;
        pl[PL_PIECES + 3 * i + 1] = (p.k0 == 0 && P.mask_first(p.b)) ? 1 : 0;
        pl[PL_PIECES + 3 * i + 2] = (p.k1 == P.nch[p.b] && P.mask_last(p.b)) ? 1 : 0;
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
    if (np == 0) {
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
            noc_async_read(ptg.get_noc_addr(b, win0 * 4), ptw, (nbytes + 63) & ~63u);
            noc_async_read_barrier();
        }
        return reinterpret_cast<volatile uint32_t*>(ptw)[e - win0];
    };

    for (uint32_t i = 0; i < np; ++i) {
        const Piece& p = pcs[i];
        const uint32_t b = p.b, g = p.g;
        const uint32_t t0 = P.t0[b], t1 = t0 + P.nt[b] - 1;
        const uint32_t lo = P.lo[b], ps = (uint32_t)P.pos[b];
        for (uint32_t k = p.k0; k < p.k1; ++k) {
            const uint32_t T0 = t0 + k * KB;
            const bool first = k == 0, last = k == P.nch[b] - 1;
            uint32_t tid[KB];
            for (uint32_t j = 0; j < KB; ++j) {
                const uint32_t T = (T0 + j) <= t1 ? T0 + j : t1;
                const uint32_t blk = pt_lookup(b, T / BST);
                tid[j] = blk * (G * HDT * BST) + g * HDT * BST + (T % BST) * HDT;  // block: [G, BST*32, HD]
            }
            cb_reserve_back(CB_K, CT);
            cb_reserve_back(CB_V, CT);
            const uint32_t wk = get_write_ptr(CB_K), wv = get_write_ptr(CB_V);
            for (uint32_t j = 0; j < KB; ++j) {
                for (uint32_t dt = 0; dt < HDT; ++dt) {
                    noc_async_read(kc.get_noc_addr(tid[j] + dt), wk + (j * HDT + dt) * KV_TILE, KV_TILE);
                }
            }
            for (uint32_t j = 0; j < KB; ++j) {
                for (uint32_t dt = 0; dt < HDT; ++dt) {
                    noc_async_read(vc.get_noc_addr(tid[j] + dt), wv + (j * HDT + dt) * KV_TILE, KV_TILE);
                }
            }
            const bool masked = (first && P.mask_first(b)) || (last && P.mask_last(b));
            if (masked) {
                // per tile row: all valid -> copy of the zero tile, none valid -> copy of the -max tile, else built
                cb_reserve_back(CB_MASK, KB);
                const uint32_t wm = get_write_ptr(CB_MASK);
                for (uint32_t j = 0; j < KB; ++j) {
                    const uint32_t tok0 = (T0 + j) * 32;
                    if (tok0 >= lo && tok0 + 31 <= ps) {
                        noc_async_read(zero_noc, wm + j * BF_TILE, BF_TILE);
                    } else if (tok0 > ps || tok0 + 31 < lo) {
                        noc_async_read(neg_noc, wm + j * BF_TILE, BF_TILE);
                    } else {
                        uint32_t row[16];  // 32 bf16 of one tile row: words 0..7 face 0, 8..15 face 1
                        for (uint32_t c = 0; c < 32; c += 2) {
                            const uint32_t t = tok0 + c;
                            const uint32_t v0 = (t >= lo && t <= ps) ? 0 : 0xFF7F;
                            const uint32_t v1 = (t + 1 >= lo && t + 1 <= ps) ? 0 : 0xFF7F;
                            row[c >> 1] = v0 | (v1 << 16);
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
            }
            noc_async_read_barrier();
            if (last) {
                // patch row pos%32 of tile row t1 with the new K/V row of user b (packed bfp8 on the H cores)
                noc_semaphore_wait_min(sem_h, 1);
                stamp(dbg, DBG_R_KV);
                const uint32_t hk = get_common_arg_val<uint32_t>(get_arg_val<uint32_t>(RA_KB) + (SLIDING ? g : 0));
                const uint32_t hv = get_common_arg_val<uint32_t>(get_arg_val<uint32_t>(RA_VB) + (SLIDING ? g : 0));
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
                noc_async_read_barrier();
                stamp(dbg, 25);
                const uint32_t jl = t1 - T0, rr = ps & 31;
                for (uint32_t kv = 0; kv < 2; ++kv) {
                    const uint32_t wbase = kv ? wv : wk;
                    for (uint32_t dt = 0; dt < HDT; ++dt) {
                        const uint32_t tile = wbase + (jl * HDT + dt) * KV_TILE;
                        const uint32_t s = pat + (kv * HDT + dt) * 64;
                        volatile uint8_t* exps = reinterpret_cast<volatile uint8_t*>(s);
                        for (uint32_t f = 0; f < 2; ++f) {
                            const uint32_t F = (rr >> 4) * 2 + f;
                            reinterpret_cast<volatile uint8_t*>(tile)[F * 16 + (rr & 15)] = exps[f * 16 + b];
                            volatile uint32_t* dm =
                                reinterpret_cast<volatile uint32_t*>(tile + 64 + F * 256 + (rr & 15) * 16);
                            volatile uint32_t* sm = reinterpret_cast<volatile uint32_t*>(s + 32 + f * 16);
                            dm[0] = sm[0];
                            dm[1] = sm[1];
                            dm[2] = sm[2];
                            dm[3] = sm[3];
                        }
                        const auto& gen = kv ? vc : kc;
                        noc_async_write(tile, gen.get_noc_addr(tid[jl] + dt), KV_TILE);
                    }
                }
                noc_async_writes_flushed();
                stamp(dbg, 26);
            }
            cb_push_back(CB_K, CT);
            cb_push_back(CB_V, CT);
            if (masked) {
                cb_push_back(CB_MASK, KB);
            }
        }
    }
    noc_async_write_barrier();
    stamp(dbg, DBG_R_END);
}
