// SPDX-License-Identifier: Apache-2.0
// MoE stage of one decode layer (per chip, TP=2 on the expert intermediate dim). See docs/MOE_STAGE.md.
//
//   logits = xm @ Wr (bf16, HiFi4, fp32 dest; 36 router cores = 9 N tiles x 4 K quarters; the q=0 core of each N
//   tile adds the other 3 partials exactly (unpack-to-dest + SFPU) and writes the logit tile into the hub's cb_lg)
//   hub: top-8 per row on BRISC + NCRISC (rows split, integer compare of fp32 keys) or forced ids from DRAM;
//        selected logits -> compact tile sel [B, 8] -> ws = softmax over the 8 (exp, FPU row sum, recip) -> scattered
//        by BRISC into the dense, pre-zeroed W [B, 256] (8 fp32 tiles); W tile 8 = sigmoid(l[:, 256]) (shared gate).
//   expert cores (b, r): bank b in 0..7, r in 0..R-1. Items = [shared, union experts ascending]; core takes items
//   i = r (mod R). Per item: gate/up column tile b (bank-b-local contiguous 128 tiles) -> h = silu(g)*u*w (one tile)
//   -> all-gather of the 8 h tiles among the 8 cores (b', r) -> down rows: out tiles j = b + 8m (bank-b-local
//   contiguous 64 tiles), accumulated in fp32 across items. Finally the 8 partial tiles go to HC cores j, which sum R
//   partials and write.
//
// DRAM layout facts used (interleaved, 8 banks, page p on bank p % 8 at bank offset (p / 8) * page_bytes):
//   Wegu [256*2048, 512] bfp8: page e*1024 + k*16 + n -> bank n%8, bank offset tile e*128 + 2k + n/8:
//     expert e, column tile b (gate) and b+8 (up) = 128 contiguous tiles (k-major, gate/up interleaved) on bank b.
//   Wed [256*256, 2048] bfp8: page e*512 + k*64 + j -> bank j%8, offset e*64 + 8k + j/8: 64 contiguous tiles on
//     bank b hold rows k=0..7, output tiles j = b + 8m (m = 0..7), k-major.
//   Wsgu / Wsd: same as expert 0 of the above.
#pragma once
#include "common.hpp"
#if defined(TRISC)
#include "api/compute/eltwise_unary/fill.h"
#endif

namespace q4::moe {

constexpr uint32_t NE = 256;
constexpr uint32_t TOPK = 8;
constexpr uint32_t KT = 64;         // hidden K tiles
constexpr uint32_t GU_TILES = 128;  // per item per bank
constexpr uint32_t DN_TILES = 64;   // per item per bank
constexpr uint32_t BFP8 = 1088;
constexpr uint32_t NPEER = 8;
#ifndef Q4_MOE_D_HX
#define Q4_MOE_D_HX 4
#endif
constexpr uint32_t D_HX = Q4_MOE_D_HX;  // h all-gather ring depth (items); cb_hx = D_HX * 8 tiles
constexpr uint32_t N_RT = 36;   // router cores (9 N tiles x 4 K quarters)
constexpr uint32_t RT_KQ = 16;  // K tiles per router core
constexpr uint32_t N_CST = 33;  // cst CB: [0] E0 (ones in col 0), [1+s] P32_s (col s -> col 0)

// Item i of the combined list (0 = shared expert, i >= 1 -> rt[i] = expert id, rt[0] = U).
struct Item {
    uint32_t gu_base, gu_off, dn_base, dn_off;  // DRAM bases and in-bank tile offsets
    uint32_t wt, ws;                            // weight column: W tile wt, column ws
};

FORCE_INLINE uint32_t n_items(uint32_t U, uint32_t r, uint32_t R) { return (U + 1 > r) ? (U + 1 - r + R - 1) / R : 0; }
// rt_static (batch-invariant routing list, union_list_static): expert e always goes to expert core core_of(e), in
// increasing id order, so a row's sum over its experts has the same association whatever the other rows route to.
// Core r's item count sits at rt[RT_CNT + r]; item t of core r at rt[r + t * R] as in the round-robin list.
constexpr uint32_t RT_CNT = 448;

#if defined(DM)
FORCE_INLINE Item
item_of(uint32_t i, volatile tt_l1_ptr uint32_t* rt, uint32_t a_sgu, uint32_t a_sd, uint32_t a_egu, uint32_t a_ed) {
    if (i == 0) {
        return Item{a_sgu, 0, a_sd, 0, 8, 0};
    }
    const uint32_t e = rt[i];
    return Item{a_egu, e * GU_TILES, a_ed, e * DN_TILES, e >> 5, e & 31};
}

// contiguous read of `ntiles` bfp8 tiles at in-bank tile offset `off` of an interleaved DRAM tensor
FORCE_INLINE void read_bank(uint32_t bank, uint32_t base, uint32_t off, uint32_t l1, uint32_t ntiles) {
    noc_async_read(get_noc_addr_from_bank_id<true>(bank, base + off * BFP8), l1, ntiles * BFP8);
}

FORCE_INLINE void sem_inc_self(uint32_t sem) { noc_semaphore_inc(get_noc_addr(sem), 1); }

// Up to 4 rectangles (x0, y0, x1, y1, n) of physical coords; n == 0 -> unused.
FORCE_INLINE void mcast_rects(const uint32_t* rc, uint32_t nrect, uint32_t src, uint32_t size) {
    for (uint32_t i = 0; i < nrect; i++) {
        const uint32_t* q = rc + 5 * i;
        if (q[4]) {
            noc_async_write_multicast(src, mc_addr(q[0], q[1], q[2], q[3], src), size, q[4]);
        }
    }
}
FORCE_INLINE void mcast_sem_rects(const uint32_t* rc, uint32_t nrect, uint32_t sem) {
    for (uint32_t i = 0; i < nrect; i++) {
        const uint32_t* q = rc + 5 * i;
        if (q[4]) {
            noc_semaphore_inc_multicast(mc_addr(q[0], q[1], q[2], q[3], sem), 1, q[4]);
        }
    }
}

// fp32 bits -> unsigned key with the same order
FORCE_INLINE uint32_t fkey(uint32_t u) { return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }

// word offset of element (row b, col c) inside a 32x32 fp32 tile
FORCE_INLINE uint32_t f32_off(uint32_t b, uint32_t c) {
    return (((b >> 4) << 1) + (c >> 4)) * 256 + (b & 15) * 16 + (c & 15);
}

// Top-8 keys of row b over logit columns [c0, c0 + nc) (fp32 tiles at lg) -> kk/ids sorted by descending key;
// ties keep the lower id. Keys: fp32 bits mapped to an unsigned order-preserving key.
FORCE_INLINE void topk_scan(const uint32_t* lg, uint32_t b, uint32_t c0, uint32_t nc, uint32_t* kk, uint32_t* ids) {
    for (uint32_t i = 0; i < TOPK; i++) {
        kk[i] = 0;
        ids[i] = 0;
    }
    uint32_t thr = 0;
    const uint32_t fr = (b >> 4) << 1, rr = (b & 15) * 16;
    for (uint32_t c = c0; c < c0 + nc; c += 16) {
        const uint32_t* p = lg + (c >> 5) * 1024 + (fr + ((c >> 4) & 1)) * 256 + rr;
        for (uint32_t i = 0; i < 16; i++) {
            const uint32_t u = p[i];
            const uint32_t k = u ^ ((uint32_t)((int32_t)u >> 31) | 0x80000000u);
            if (k > thr) {
                uint32_t j = TOPK - 1;
                while (j > 0 && kk[j - 1] < k) {
                    kk[j] = kk[j - 1];
                    ids[j] = ids[j - 1];
                    j--;
                }
                kk[j] = k;
                ids[j] = c + i;
                thr = kk[TOPK - 1];
            }
        }
    }
}
FORCE_INLINE uint32_t unkey(uint32_t k) { return (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k; }

// Half h of the routing scan (h = 0: BRISC, columns 0..127; h = 1: NCRISC, columns 128..255) for rows b < B:
// scratch tk[(h * 32 + b) * 16 + 0..7] = keys, [+ 8..15] = ids.
FORCE_INLINE void topk_half(uint32_t h, uint32_t B, uint32_t a_lg_l1, uint32_t a_tk_l1) {
    invalidate_l1_cache();
    const uint32_t* lg = reinterpret_cast<const uint32_t*>(a_lg_l1);
    volatile tt_l1_ptr uint32_t* tk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_tk_l1);
    uint32_t kk[TOPK], ids[TOPK];
    for (uint32_t b = 0; b < B; b++) {
        topk_scan(lg, b, h * 128, 128, kk, ids);
        volatile tt_l1_ptr uint32_t* o = tk + (h * 32 + b) * 16;
        for (uint32_t i = 0; i < TOPK; i++) {
            o[i] = kk[i];
            o[8 + i] = ids[i];
        }
    }
}

// Routing of rows b < B (BRISC, after both halves): merge the two top-8 lists (or take the forced ids), write the
// selected logits into the sel tile (row b, cols 0..7), the ids into ido[b*8 + i], and the union list into rt
// (rt[0] = U, rt[1..U] ascending ids).
FORCE_INLINE void route_merge(
    uint32_t B,
    bool forced,
    uint32_t a_lg_l1,
    uint32_t a_tk_l1,
    uint32_t a_sel_l1,
    uint32_t a_fid_l1,
    uint32_t a_ido_l1,
    uint32_t a_rt_l1,
    uint32_t act = 0xFFFFFFFFu) {
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_lg_l1);
    const volatile tt_l1_ptr uint32_t* tk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_tk_l1);
    volatile tt_l1_ptr uint32_t* sel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_sel_l1);
    const volatile tt_l1_ptr uint32_t* fid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_fid_l1);
    volatile tt_l1_ptr uint32_t* ido = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido_l1);
    volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_rt_l1);
    uint32_t bm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t b = 0; b < B; b++) {
        uint32_t ids[TOPK], vals[TOPK];
        if (forced) {
            for (uint32_t i = 0; i < TOPK; i++) {
                ids[i] = fid[b * TOPK + i] & 255;
                vals[i] = lg[(ids[i] >> 5) * 1024 + f32_off(b, ids[i] & 31)];
            }
        } else {
            const volatile tt_l1_ptr uint32_t* x = tk + b * 16;
            const volatile tt_l1_ptr uint32_t* y = tk + (32 + b) * 16;
            uint32_t i0 = 0, i1 = 0;
            for (uint32_t i = 0; i < TOPK; i++) {
                if (x[i0] >= y[i1]) {  // equal keys: half 0 has the lower id
                    vals[i] = unkey(x[i0]);
                    ids[i] = x[8 + i0];
                    i0++;
                } else {
                    vals[i] = unkey(y[i1]);
                    ids[i] = y[8 + i1];
                    i1++;
                }
            }
        }
        const bool on = (act >> b) & 1;  // inactive slot: ids/logits written (valid W scatter), not in the union
        for (uint32_t i = 0; i < TOPK; i++) {
            const uint32_t e = ids[i];
            ido[b * TOPK + i] = e;
            sel[f32_off(b, i)] = vals[i];
            if (on) {
                bm[e >> 5] |= 1u << (e & 31);
            }
        }
    }
    uint32_t U = 0;
    for (uint32_t w = 0; w < 8; w++) {
        uint32_t m = bm[w];
        while (m) {
            const uint32_t bit = __builtin_ctz(m);
            m &= m - 1;
            rt[1 + U] = w * 32 + bit;
            U++;
        }
    }
    rt[0] = U;
}

// ---- distributed top-k: router q=0 core of logit tile n (n < 8) computes per-row top-8 of its 32 columns and
// sends (keys[8], ids[8]) per row to the hub's cb_tk at [(n * 32 + b) * 16]; the hub merges the 8 sorted lists.
FORCE_INLINE void topk_tile_row(const uint32_t* t, uint32_t n, uint32_t b, volatile tt_l1_ptr uint32_t* o) {
    uint32_t kk[TOPK], ids[TOPK];
    for (uint32_t i = 0; i < TOPK; i++) {
        kk[i] = 0;
        ids[i] = 0;
    }
    uint32_t thr = 0;
    const uint32_t fr = (b >> 4) << 1, rr = (b & 15) * 16;
    for (uint32_t h = 0; h < 2; h++) {
        const uint32_t* p = t + (fr + h) * 256 + rr;
        for (uint32_t i = 0; i < 16; i++) {
            const uint32_t u = p[i];
            const uint32_t k = u ^ ((uint32_t)((int32_t)u >> 31) | 0x80000000u);
            if (k > thr) {
                uint32_t j = TOPK - 1;
                while (j > 0 && kk[j - 1] < k) {
                    kk[j] = kk[j - 1];
                    ids[j] = ids[j - 1];
                    j--;
                }
                kk[j] = k;
                ids[j] = n * 32 + h * 16 + i;
                thr = kk[TOPK - 1];
            }
        }
    }
    for (uint32_t i = 0; i < TOPK; i++) {
        o[i] = kk[i];
        o[8 + i] = ids[i];
    }
}
// rows b = b0, b0 + step, ... < B of logit tile n (at a_t) -> hub cb_tk (address a_tk there), then one increment of
// sem
FORCE_INLINE void topk_tile_send(
    uint32_t a_t,
    uint32_t n,
    uint32_t b0,
    uint32_t B,
    uint32_t a_scr,
    uint32_t hx,
    uint32_t hy,
    uint32_t a_tk,
    uint32_t sem,
    uint32_t step = 2,
    uint32_t act = 0xFFFFFFFFu) {
    invalidate_l1_cache();
    const uint32_t* t = reinterpret_cast<const uint32_t*>(a_t);
    volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_scr);
    for (uint32_t b = b0; b < B; b += step) {
        if (!((act >> b) & 1)) {  // inactive slot: no candidates (the hub skips the row too)
            continue;
        }
        topk_tile_row(t, n, b, scr + b * 16);
        noc_async_write(a_scr + b * 64, get_noc_addr(hx, hy, a_tk + (n * 32 + b) * 64), 64);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, sem), 1);
    noc_async_atomic_barrier();
}
// ---- tk_merge: row b's 8 candidate lists are merged on router b (ridx b < 32) instead of serially on the hub.
// Sender: row b of logit tile n -> router b's cb_tkr slot n (64 B), then one increment of its sem_tkr per row.
template <typename XY>
FORCE_INLINE void topk_tile_send_m(
    uint32_t a_t,
    uint32_t n,
    uint32_t b0,
    uint32_t B,
    uint32_t a_scr,
    uint32_t a_tkr,
    uint32_t sem_tkr,
    uint32_t step,
    uint32_t act,
    XY xy) {
    invalidate_l1_cache();
    const uint32_t* t = reinterpret_cast<const uint32_t*>(a_t);
    volatile tt_l1_ptr uint32_t* scr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_scr);
    for (uint32_t b = b0; b < B; b += step) {
        if (!((act >> b) & 1)) {
            continue;
        }
        topk_tile_row(t, n, b, scr + b * 16);
        uint32_t x, y;
        xy(b, x, y);
        noc_async_write(a_scr + b * 64, get_noc_addr(x, y, a_tkr + n * 64), 64);
    }
    noc_async_write_barrier();
    for (uint32_t b = b0; b < B; b += step) {
        if ((act >> b) & 1) {
            uint32_t x, y;
            xy(b, x, y);
            noc_semaphore_inc(get_noc_addr(x, y, sem_tkr), 1);
        }
    }
    noc_async_atomic_barrier();
}
// Merger (router b): merge the 8 sorted lists in cb_tkr into one record [8 selected logits (fp32 bits), 8 ids,
// 8 bitmap words] (96 B) -> the hub's staging area a_dst, then one increment of the hub's sem.
FORCE_INLINE void topk_merge_send(
    uint32_t a_tkr, uint32_t a_rec, uint32_t hx, uint32_t hy, uint32_t a_dst, uint32_t sem) {
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* tk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_tkr);
    volatile tt_l1_ptr uint32_t* rec = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_rec);
    uint32_t pos[8], head[8], bm[8];
    for (uint32_t n = 0; n < 8; n++) {
        pos[n] = 0;
        head[n] = tk[n * 16];
        bm[n] = 0;
    }
    for (uint32_t i = 0; i < TOPK; i++) {
        uint32_t best = 0, bk = 0;
        for (uint32_t n = 0; n < 8; n++) {  // equal keys: the lower n (lower ids) wins (as topk_merge_rows)
            if (head[n] > bk) {
                bk = head[n];
                best = n;
            }
        }
        const uint32_t e = tk[best * 16 + 8 + pos[best]];
        pos[best]++;
        head[best] = pos[best] < TOPK ? tk[best * 16 + pos[best]] : 0;
        rec[i] = unkey(bk);
        rec[8 + i] = e;
        bm[e >> 5] |= 1u << (e & 31);
    }
    for (uint32_t w = 0; w < 8; w++) {
        rec[16 + w] = bm[w];
    }
    noc_async_write(a_rec, get_noc_addr(hx, hy, a_dst), 96);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, sem), 1);
    noc_async_atomic_barrier();
}
// Hub: rows' records (staging, 128 B apart) -> ido, sel, bitmap; inactive rows: ids 0..7, logit 0 (as
// topk_merge_rows)
FORCE_INLINE void topk_collect(
    uint32_t b0,
    uint32_t B,
    uint32_t act,
    uint32_t a_stage,
    uint32_t a_sel,
    uint32_t a_ido,
    volatile tt_l1_ptr uint32_t* bm_out) {  // rows b0, b0 + 2, ... (the hub's NCRISC and BRISC split the rows)
    // plain (non-volatile) pointers after one invalidate: the loads pipeline (volatile: 7.6 us for 32 rows)
    asm volatile("" ::: "memory");
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
    const uint32_t* st = reinterpret_cast<const uint32_t*>(a_stage);
    uint32_t* sel = reinterpret_cast<uint32_t*>(a_sel);
    uint32_t* ido = reinterpret_cast<uint32_t*>(a_ido);
    uint32_t bm0 = 0, bm1 = 0, bm2 = 0, bm3 = 0, bm4 = 0, bm5 = 0, bm6 = 0, bm7 = 0;
    for (uint32_t b = b0; b < B; b += 2) {
        uint32_t* io = ido + b * TOPK;
        uint32_t* so = sel + f32_off(b, 0);  // columns 0..7 of row b are contiguous
        if (!((act >> b) & 1)) {
            for (uint32_t i = 0; i < TOPK; i++) {
                io[i] = i;
                so[i] = 0;
            }
            continue;
        }
        const uint32_t* r = st + b * 32;
        for (uint32_t i = 0; i < TOPK; i++) {
            so[i] = r[i];
            io[i] = r[8 + i];
        }
        bm0 |= r[16];
        bm1 |= r[17];
        bm2 |= r[18];
        bm3 |= r[19];
        bm4 |= r[20];
        bm5 |= r[21];
        bm6 |= r[22];
        bm7 |= r[23];
    }
    bm_out[0] = bm0;
    bm_out[1] = bm1;
    bm_out[2] = bm2;
    bm_out[3] = bm3;
    bm_out[4] = bm4;
    bm_out[5] = bm5;
    bm_out[6] = bm6;
    bm_out[7] = bm7;
    asm volatile("" ::: "memory");
}
// hub: merge the 8 candidate lists of rows b = b0, b0 + 2, ... < B -> sel row b (selected logits), ido, bitmap
FORCE_INLINE void topk_merge_rows(
    uint32_t b0,
    uint32_t B,
    uint32_t a_tk,
    uint32_t a_sel,
    uint32_t a_ido,
    volatile tt_l1_ptr uint32_t* bm_out,
    uint32_t act = 0xFFFFFFFFu) {
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* tk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_tk);
    volatile tt_l1_ptr uint32_t* sel = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_sel);
    volatile tt_l1_ptr uint32_t* ido = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido);
    uint32_t bm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t b = b0; b < B; b += 2) {
        if (!((act >> b) & 1)) {  // inactive slot: ids 0..7 with logit 0 (a valid W scatter), nothing in the union
            for (uint32_t i = 0; i < TOPK; i++) {
                ido[b * TOPK + i] = i;
                sel[f32_off(b, i)] = 0;
            }
            continue;
        }
        // list heads kept in registers: one L1 load per consumed entry instead of 8 per output (RISC L1 loads are
        // slow: the merge of 16 rows took ~20 us at B=32)
        uint32_t pos[8], head[8];
        for (uint32_t n = 0; n < 8; n++) {
            pos[n] = 0;
            head[n] = tk[(n * 32 + b) * 16];
        }
        for (uint32_t i = 0; i < TOPK; i++) {
            uint32_t best = 0, bk = 0;
            for (uint32_t n = 0; n < 8; n++) {  // equal keys: the lower n (lower ids) wins
                if (head[n] > bk) {
                    bk = head[n];
                    best = n;
                }
            }
            const uint32_t e = tk[(best * 32 + b) * 16 + 8 + pos[best]];
            pos[best]++;
            head[best] = pos[best] < TOPK ? tk[(best * 32 + b) * 16 + pos[best]] : 0;
            ido[b * TOPK + i] = e;
            sel[f32_off(b, i)] = unkey(bk);
            bm[e >> 5] |= 1u << (e & 31);
        }
    }
    for (uint32_t w = 0; w < 8; w++) {
        bm_out[w] = bm[w];
    }
}
FORCE_INLINE void union_list(
    const volatile tt_l1_ptr uint32_t* bm0, const volatile tt_l1_ptr uint32_t* bm1, volatile tt_l1_ptr uint32_t* rt) {
    uint32_t U = 0;
    for (uint32_t w = 0; w < 8; w++) {
        uint32_t m = bm0[w] | bm1[w];
        while (m) {
            const uint32_t bit = __builtin_ctz(m);
            m &= m - 1;
            rt[1 + U] = w * 32 + bit;
            U++;
        }
    }
    rt[0] = U;
}

// core_of(e): the fixed expert -> core map (moe_layer.py rt_map: popularity-balanced per layer, or e % R)
template <typename P, typename F>
FORCE_INLINE void union_list_static(P bm0, P bm1, volatile tt_l1_ptr uint32_t* rt, uint32_t R, F core_of) {
    uint32_t U = 0;
    for (uint32_t r = 0; r < R; r++) {
        uint32_t t = r == 0 ? 1 : 0;  // item 0 of core 0: the shared expert
        for (uint32_t w = 0; w < 8; w++) {
            uint32_t m = bm0[w] | bm1[w];
            while (m) {
                const uint32_t e = w * 32 + __builtin_ctz(m);
                m &= m - 1;
                if (core_of(e) == r) {
                    rt[r + t * R] = e;
                    t++;
                }
            }
        }
        rt[RT_CNT + r] = t;
        U += t;
    }
    rt[0] = U - 1;  // experts in the union (as union_list)
}

// dense W[b, ids[b][i]] = ws[b, i] (W pre-zeroed by TRISC)
FORCE_INLINE void scatter_weights(uint32_t B, uint32_t a_ws_l1, uint32_t a_ido_l1, uint32_t a_W_l1) {
    invalidate_l1_cache();
    const volatile tt_l1_ptr uint32_t* ws = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ws_l1);
    const volatile tt_l1_ptr uint32_t* ido = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido_l1);
    volatile tt_l1_ptr uint32_t* W = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_W_l1);
    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t i = 0; i < TOPK; i++) {
            const uint32_t e = ido[b * TOPK + i];
            W[(e >> 5) * 1024 + f32_off(b, e & 31)] = ws[f32_off(b, i)];
        }
    }
}

// Pipelined reads of fixed-size blocks into a ring CB (transaction ids 1..depth; up to `depth` blocks in flight).
// gu_split (dynamic NOC mode): odd blocks go over the other NOC (the down stream is on NCRISC's NOC1, gate/up on
// BRISC's NOC0; hardware.md: ~2:1 NOC1:NOC0 streams faster), the NOC of each block in flight kept per slot.
struct ReadPipe {
    uint32_t cb, bt, bytes, base, end, wr, pending, issued, retired, depth;
    uint8_t nc[32];
};
FORCE_INLINE void rp_init(ReadPipe& p, uint32_t cb, uint32_t bt, uint32_t ring_blocks, uint32_t depth) {
    p.cb = cb;
    p.bt = bt;
    p.bytes = bt * BFP8;
    p.base = get_write_ptr(cb);
    p.end = p.base + ring_blocks * p.bytes;
    p.wr = p.base;
    p.pending = p.issued = p.retired = 0;
    p.depth = depth;
}
FORCE_INLINE void rp_retire(ReadPipe& p) {
    noc_async_read_barrier_with_trid((p.retired % p.depth) + 1, p.nc[p.retired % p.depth]);
    cb_push_back(p.cb, p.bt);
    p.pending--;
    p.retired++;
}
constexpr uint32_t PKT = 8 * BFP8;  // read packet (8 tiles, <= NOC_MAX_BURST_SIZE)
FORCE_INLINE void rp_issue(ReadPipe& p, uint32_t bank, uint32_t addr) {
    if (p.pending == p.depth) {
        rp_retire(p);
    }
    cb_reserve_back(p.cb, (p.pending + 1) * p.bt);
    const uint32_t trid = (p.issued % p.depth) + 1;
    // gu_split = n > 0: every n-th block on the other NOC (2: alternate; 4: balances the NCRISC down stream, which
    // reads 1/3 of an item's bytes on the other NOC; one NOC caps a bank at ~42-49 GB/s, both reach ~63: bench_dram)
    constexpr uint32_t GS = NCT("gu_split");
    const uint8_t nc = (GS && (p.issued % (GS ? GS : 1)) == GS - 1) ? uint8_t(1 - noc_index) : uint8_t(noc_index);
    p.nc[p.issued % p.depth] = nc;
    const uint64_t src = get_noc_addr_from_bank_id<true>(bank, addr, nc);
    noc_async_read_set_trid(trid, nc);
    noc_async_read_one_packet_set_state(src, PKT, 0, nc);
    for (uint32_t o = 0; o < p.bytes; o += PKT) {
        noc_async_read_one_packet_with_state_with_trid((uint32_t)src, o, p.wr + o, trid, nc);
    }
    p.wr += p.bytes;
    if (p.wr >= p.end) {
        p.wr = p.base;
    }
    p.pending++;
    p.issued++;
}
FORCE_INLINE void rp_flush(ReadPipe& p) {
    while (p.pending) {
        rp_retire(p);
    }
    noc_async_read_set_trid(0, 0);
    noc_async_read_set_trid(0, 1);
}
#endif

#if defined(TRISC)
// matmul with an explicit fidelity (the kernel-wide MATH_FIDELITY is HiFi4 for the router)
template <MathFidelity F>
ALWI void mm_init_f(uint32_t in0, uint32_t in1) {
    state_configure(in1, in0, __builtin_LINE());
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0)));
}
template <MathFidelity F>
ALWI void mm_f(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst)));
}

// block variant: in1 tiles i1 .. i1 + ct - 1 -> DEST dst .. dst + ct - 1 (srcB = in0 tile loaded once)
template <MathFidelity F>
ALWI void mmb_init_f(uint32_t in0, uint32_t in1, uint32_t ct) {
    state_configure(in1, in0, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, 0, ct, 1, 1)));
    MATH((llk_math_matmul_init<F, MM_THROTTLE>(in0, in1, 0, ct, 1)));
}
template <MathFidelity F>
ALWI void mmb_f(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst, uint32_t ct) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1, ct, 1, 1)));
    MATH((llk_math_matmul<F, MM_THROTTLE>(dst, ct, 1)));
}

// ---- router core: partial logits over K tiles [16q, 16q+16) for one N tile. The q = 0 core adds the 3 other
// partials (cb_rq, fp32, exact via unpack-to-dest + SFPU add) -> cb_rpo = logit tile.
template <class C>
ALWI void router_partial(uint32_t q) {
    cb_wait_front(C::cb_xm, KT);
    cb_wait_front(C::cb_wr, RT_KQ);
    cb_reserve_back(C::cb_rpo, 1);
    tile_regs_acquire();
    cfg_mm(C::cb_xm, C::cb_wr, C::cb_rpo);
    matmul_init(C::cb_xm, C::cb_wr);  // kernel fidelity: HiFi4
    for (uint32_t k = 0; k < RT_KQ; k++) {
        matmul_tiles(C::cb_xm, C::cb_wr, q * RT_KQ + k, k, 0);
    }
    if (q == 0) {
        cb_wait_front(C::cb_rq, 3);
        cfg_un(C::cb_rq, C::cb_rpo);
        copy_init(C::cb_rq);
        for (uint32_t i = 0; i < 3; i++) {
            copy_tile(C::cb_rq, i, 1 + i);
        }
        add_binary_tile_init();
        add_binary_tile(1, 2, 1);
        add_binary_tile(0, 3, 0);
        add_binary_tile(0, 1, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_rpo, 0);
    tile_regs_release();
    cb_push_back(C::cb_rpo, 1);
}

// ---- hub: (1) W tiles 0..7 = 0 and sel = -1e30 (BRISC/NCRISC then write the selected entries);
// (2) W tile 8 = sigmoid(l[:, 256]) once the logits arrived; push W (BRISC scatters into it before the multicast);
// (3) after the routing token: ws = exp(sel) / rowsum(exp(sel)) -> cb_ws.
template <class C>
ALWI void hub_compute() {
    cb_reserve_back(C::cb_W, 9);
    pack_reconfig_data_format(C::cb_W);
    for (uint32_t t = 0; t < 8; t++) {
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, C::cb_W, t);
        tile_regs_release();
    }
    cb_reserve_back(C::cb_sel, 1);
    pack_reconfig_data_format(C::cb_sel);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(0, -1e30f);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_sel, 0);
    tile_regs_release();
    cb_push_back(C::cb_sel, 1);
    cb_wait_front(C::cb_lg, 9);
    tile_regs_acquire();
    cfg_un(C::cb_lg, C::cb_W);
    copy_init(C::cb_lg);
    copy_tile(C::cb_lg, 8, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_W, 8);
    tile_regs_release();
    cb_push_back(C::cb_W, 9);
    // weights of the selected experts
    cb_wait_front(C::cb_tok, 1);
    cb_wait_front(C::cb_sel, 1);
    cb_wait_front(C::cb_cst, 1);
    cb_reserve_back(C::cb_p, 1);
    tile_regs_acquire();
    cfg_un(C::cb_sel, C::cb_p);
    copy_init(C::cb_sel);
    copy_tile(C::cb_sel, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_p, 0);
    tile_regs_release();
    cb_push_back(C::cb_p, 1);
    cb_wait_front(C::cb_p, 1);
    cb_reserve_back(C::cb_s, 1);
    cfg_mm(C::cb_p, C::cb_cst, C::cb_s);
    matmul_init(C::cb_p, C::cb_cst);
    tile_regs_acquire();
    matmul_tiles(C::cb_p, C::cb_cst, 0, 0 /*E0: row sums -> column 0*/, 0);
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x0da24260u);  // 1e-30: rows >= B -> weight 0, not NaN
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_s, 0);
    tile_regs_release();
    cb_push_back(C::cb_s, 1);
    cb_wait_front(C::cb_s, 1);
    cb_reserve_back(C::cb_ws, 1);
    cfg_bin(C::cb_p, C::cb_s, C::cb_ws);
    mul_bcast_cols_init(C::cb_p, C::cb_s);
    tile_regs_acquire();
    mul_tiles_bcast_cols(C::cb_p, C::cb_s, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_ws, 0);
    tile_regs_release();
    cb_push_back(C::cb_ws, 1);
}

// ---- expert core: gate/up of one item for intermediate column tile b -> h = silu(g) * u * w -> cb_h (bf16)
template <class C, uint32_t KB>
ALWI void gu_item(uint32_t wt, uint32_t ws) {
    constexpr uint32_t BT = 2 * KB;
    tile_regs_acquire();
    cfg_mm(C::cb_xm, C::cb_gu, C::cb_h);
    mmb_init_f<MathFidelity::HiFi2>(C::cb_xm, C::cb_gu, 2);
    for (uint32_t k0 = 0; k0 < KT; k0 += KB) {
        cb_wait_front(C::cb_gu, BT);
        for (uint32_t kk = 0; kk < KB; kk++) {
            mmb_f<MathFidelity::HiFi2>(C::cb_xm, C::cb_gu, k0 + kk, 2 * kk, 0, 2);  // gate -> 0, up -> 1
        }
        cb_pop_front(C::cb_gu, BT);
    }
    silu_tile_init();
    silu_tile(0);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    // weight column (W tile wt, column ws) -> column 0 of dst 2 (selector matmul, HiFi4)
    cb_wait_front(C::cb_W, 9);
    cb_wait_front(C::cb_cst, N_CST);
    cfg_mm(C::cb_W, C::cb_cst, C::cb_h);
    matmul_init(C::cb_W, C::cb_cst);
    matmul_tiles(C::cb_W, C::cb_cst, wt, 1 + ws, 2);
    sfpu_mul_bcast_col_init();
    sfpu_mul_bcast_col(0, 2);
    tile_regs_commit();
    cb_reserve_back(C::cb_h, 1);
    tile_regs_wait();
    pack_to(0, C::cb_h, 0);
    tile_regs_release();
    cb_push_back(C::cb_h, 1);
}

// ---- expert core: down rows of one item: acc[m] += sum_k hx[k] @ dn[k*8+m] (fp32, reloaded via unpack-to-dest)
template <class C>
ALWI void dn_item(bool first, bool last) {
    const uint32_t out = last ? C::cb_po : C::cb_acc;
    cb_wait_front(C::cb_hx, NPEER);
    cb_wait_front(C::cb_dn, DN_TILES);
    if (!first) {
        cb_wait_front(C::cb_acc, 8);
    }
    cb_reserve_back(out, 8);
    for (uint32_t p = 0; p < 2; p++) {
        tile_regs_acquire();
        if (!first) {
            cfg_un(C::cb_acc, out);
            copy_init(C::cb_acc);
            for (uint32_t i = 0; i < 4; i++) {
                copy_tile(C::cb_acc, 4 * p + i, i);
            }
        }
        cfg_mm(C::cb_hx, C::cb_dn, out);
        mmb_init_f<MathFidelity::HiFi2>(C::cb_hx, C::cb_dn, 4);
        for (uint32_t k = 0; k < 8; k++) {
            mmb_f<MathFidelity::HiFi2>(C::cb_hx, C::cb_dn, k, k * 8 + 4 * p, 0, 4);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < 4; i++) {
            pack_to(i, out, 4 * p + i);
        }
        tile_regs_release();
    }
    cb_push_back(out, 8);
    if (!first) {
        cb_pop_front(C::cb_acc, 8);
    }
    cb_pop_front(C::cb_hx, NPEER);
    cb_pop_front(C::cb_dn, DN_TILES);
}

template <class C>
ALWI void zero_po() {
    cb_reserve_back(C::cb_po, 8);
    pack_reconfig_data_format(C::cb_po);
    for (uint32_t t = 0; t < 8; t++) {
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, C::cb_po, t);
        tile_regs_release();
    }
    cb_push_back(C::cb_po, 8);
}

// ---- expert core TRISC: whole item sequence (items i = r, r+R, ...; pipeline GU(t+1) before D(t))
template <class C, uint32_t KB>
ALWI void expert_compute(uint32_t r, uint32_t R) {
    cb_wait_front(C::cb_xm, KT);
    if (r == 0) {
        gu_item<C, KB>(8, 0);  // shared expert: weight = sigmoid gate (W tile 8, column 0)
    }
    cb_wait_front(C::cb_rt, 1);
    const uint32_t U = read_tile_value(C::cb_rt, 0, 0);
    const uint32_t n = C::rt_static ? read_tile_value(C::cb_rt, 0, RT_CNT + r) : n_items(U, r, R);
    if (n == 0) {
        zero_po<C>();
        return;
    }
    auto gu = [&](uint32_t t) {
        const uint32_t i = r + t * R;
        if (i == 0) {
            return;  // done above
        }
        const uint32_t e = read_tile_value(C::cb_rt, 0, i);
        gu_item<C, KB>(e >> 5, e & 31);
    };
    gu(0);
    for (uint32_t t = 0; t < n; t++) {
        if (t + 1 < n) {
            gu(t + 1);
        }
        dn_item<C>(t == 0, t + 1 == n);
    }
}

// ---- HC core: sum R fp32 partials -> bf16 output tile
template <class C>
ALWI void hc_sum(uint32_t R) {
    cb_wait_front(C::cb_pin, R);
    cb_reserve_back(C::cb_out, 1);
    tile_regs_acquire();
    cfg_un(C::cb_pin, C::cb_out);
    copy_init(C::cb_pin);
    for (uint32_t i = 0; i < R; i++) {
        copy_tile(C::cb_pin, i, i);
    }
    add_binary_tile_init();
    for (uint32_t i = 1; i < R; i++) {
        add_binary_tile(0, i, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_out, 0);
    tile_regs_release();
    cb_push_back(C::cb_out, 1);
}
#endif

}  // namespace q4::moe
