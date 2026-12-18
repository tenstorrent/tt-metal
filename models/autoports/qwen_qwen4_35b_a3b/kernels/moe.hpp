// SPDX-License-Identifier: Apache-2.0
// MoE stage of one decode layer (per chip, TP=2 on the expert intermediate dim). See docs/MOE_STAGE.md.
//
//   logits = xm @ Wr (bf16, HiFi4, fp32 acc; 36 router cores = 9 N tiles x 4 K quarters, exact fp32 sum on the hub)
//   hub: top-8 per row on BRISC (integer compare of fp32 keys) or forced ids from DRAM -> 0/1 mask rows;
//        W = exp(l) * mask / rowsum (SFPU/FPU), shared gate sigmoid(l[:,256]) -> W tile 8.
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
constexpr uint32_t D_HX = 4;    // h all-gather ring depth (items)
constexpr uint32_t N_RT = 36;   // router cores (9 N tiles x 4 K quarters)
constexpr uint32_t RT_KQ = 16;  // K tiles per router core
constexpr uint32_t N_CST = 33;  // cst CB: [0] E0 (ones in col 0), [1+s] P32_s (col s -> col 0)

// Item i of the combined list (0 = shared expert, i >= 1 -> rt[i] = expert id, rt[0] = U).
struct Item {
    uint32_t gu_base, gu_off, dn_base, dn_off;  // DRAM bases and in-bank tile offsets
    uint32_t wt, ws;                            // weight column: W tile wt, column ws
};

FORCE_INLINE uint32_t n_items(uint32_t U, uint32_t r, uint32_t R) { return (U + 1 > r) ? (U + 1 - r + R - 1) / R : 0; }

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

// Top-8 of row b over 256 logits (8 fp32 tiles at lg). ids sorted by descending logit; ties keep the lower id.
FORCE_INLINE void topk_row(const volatile tt_l1_ptr uint32_t* lg, uint32_t b, uint32_t* ids) {
    uint32_t kk[TOPK];
    for (uint32_t i = 0; i < TOPK; i++) {
        kk[i] = 0;
        ids[i] = 0;
    }
    const uint32_t fr = (b >> 4) << 1, rr = (b & 15) * 16;
    for (uint32_t t = 0; t < 8; t++) {
        for (uint32_t h = 0; h < 2; h++) {
            const volatile tt_l1_ptr uint32_t* p = lg + t * 1024 + (fr + h) * 256 + rr;
            const uint32_t c0 = t * 32 + h * 16;
            for (uint32_t c = 0; c < 16; c++) {
                const uint32_t k = fkey(p[c]);
                if (k > kk[TOPK - 1]) {
                    uint32_t j = TOPK - 1;
                    while (j > 0 && kk[j - 1] < k) {
                        kk[j] = kk[j - 1];
                        ids[j] = ids[j - 1];
                        j--;
                    }
                    kk[j] = k;
                    ids[j] = c0 + c;
                }
            }
        }
    }
}

// Hub routing: rows b < B. Writes 1.0 at the selected ids into the (pre-zeroed) fp32 mask tiles, the ids
// (row-major [B, 8] uint32) into ido, and the union list into rt (rt[0] = U, rt[1..U] ascending ids).
FORCE_INLINE void route(
    uint32_t B,
    bool forced,
    uint32_t a_lg_l1,
    uint32_t a_mask_l1,
    uint32_t a_fid_l1,
    uint32_t a_ido_l1,
    uint32_t a_rt_l1) {
    const volatile tt_l1_ptr uint32_t* lg = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_lg_l1);
    volatile tt_l1_ptr uint32_t* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_mask_l1);
    const volatile tt_l1_ptr uint32_t* fid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_fid_l1);
    volatile tt_l1_ptr uint32_t* ido = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_ido_l1);
    volatile tt_l1_ptr uint32_t* rt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a_rt_l1);
    uint32_t bm[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t ids[TOPK];
    for (uint32_t b = 0; b < B; b++) {
        if (forced) {
            for (uint32_t i = 0; i < TOPK; i++) {
                ids[i] = fid[b * TOPK + i] & 255;
            }
        } else {
            topk_row(lg, b, ids);
        }
        for (uint32_t i = 0; i < TOPK; i++) {
            const uint32_t e = ids[i];
            ido[b * TOPK + i] = e;
            mask[(e >> 5) * 1024 + f32_off(b, e & 31)] = 0x3f800000u;
            bm[e >> 5] |= 1u << (e & 31);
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

// ---- router core: partial logits over K tiles [16q, 16q+16) for one N tile -> cb_rpo (fp32)
template <class C>
ALWI void router_partial(uint32_t q) {
    cb_wait_front(C::cb_xm, KT);
    cb_wait_front(C::cb_wr, RT_KQ);
    cb_reserve_back(C::cb_rpo, 1);
    cfg_mm(C::cb_xm, C::cb_wr, C::cb_rpo);
    matmul_init(C::cb_xm, C::cb_wr);  // kernel fidelity: HiFi4
    tile_regs_acquire();
    for (uint32_t k = 0; k < RT_KQ; k++) {
        matmul_tiles(C::cb_xm, C::cb_wr, q * RT_KQ + k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_rpo, 0);
    tile_regs_release();
    cb_push_back(C::cb_rpo, 1);
}

// ---- hub: zero mask tiles (BRISC then writes the selected entries)
template <class C>
ALWI void hub_zero_mask() {
    cb_reserve_back(C::cb_mask, 8);
    pack_reconfig_data_format(C::cb_mask);
    for (uint32_t t = 0; t < 8; t++) {
        tile_regs_acquire();
        fill_tile_init();
        fill_tile(0, 0.0f);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, C::cb_mask, t);
        tile_regs_release();
    }
    cb_push_back(C::cb_mask, 8);
}

// ---- hub: logits = exact fp32 sum of the 4 K-quarter partials per N tile (unpack-to-dest + SFPU add)
template <class C>
ALWI void hub_logits() {
    cb_wait_front(C::cb_rp, 4 * 9);
    cb_reserve_back(C::cb_lg, 9);
    for (uint32_t n = 0; n < 9; n++) {
        tile_regs_acquire();
        cfg_un(C::cb_rp, C::cb_lg);
        copy_init(C::cb_rp);
        for (uint32_t q = 0; q < 4; q++) {
            copy_tile(C::cb_rp, n * 4 + q, q);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, C::cb_lg, n);
        tile_regs_release();
    }
    cb_push_back(C::cb_lg, 9);
}

// ---- hub: W[t] = exp(l_t) * mask_t / rowsum (t < 8), W[8] = sigmoid(l_8) (column 0 = shared gate)
template <class C>
ALWI void hub_weights() {
    cb_wait_front(C::cb_tok, 1);
    cb_wait_front(C::cb_mask, 8);
    cb_wait_front(C::cb_lg, 9);
    cb_wait_front(C::cb_cst, 1);
    cb_reserve_back(C::cb_p, 8);
    for (uint32_t t = 0; t < 8; t++) {
        tile_regs_acquire();
        cfg_un(C::cb_lg, C::cb_p);
        copy_init(C::cb_lg);
        copy_tile(C::cb_lg, t, 0);
        exp_tile_init();
        exp_tile(0);
        cfg_un(C::cb_mask, C::cb_p);
        copy_init(C::cb_mask);
        copy_tile(C::cb_mask, t, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, C::cb_p, t);
        tile_regs_release();
    }
    cb_push_back(C::cb_p, 8);
    cb_wait_front(C::cb_p, 8);
    cb_reserve_back(C::cb_s, 1);
    cfg_mm(C::cb_p, C::cb_cst, C::cb_s);
    matmul_init(C::cb_p, C::cb_cst);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 8; t++) {
        matmul_tiles(C::cb_p, C::cb_cst, t, 0 /*E0*/, 0);
    }
    binop_with_scalar_tile_init();
    add_unary_tile(0, 0x0da24260u);  // 1e-30: rows without experts -> 0 weights, not NaN
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, C::cb_s, 0);
    tile_regs_release();
    cb_push_back(C::cb_s, 1);
    cb_wait_front(C::cb_s, 1);
    cb_reserve_back(C::cb_W, 9);
    cfg_bin(C::cb_p, C::cb_s, C::cb_W);
    mul_bcast_cols_init(C::cb_p, C::cb_s);
    for (uint32_t t = 0; t < 8; t++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(C::cb_p, C::cb_s, t, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, C::cb_W, t);
        tile_regs_release();
    }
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
}

// ---- expert core: gate/up of one item for intermediate column tile b -> h = silu(g) * u * w -> cb_h (bf16)
template <class C, uint32_t KB>
ALWI void gu_item(uint32_t wt, uint32_t ws) {
    constexpr uint32_t BT = 2 * KB;
    tile_regs_acquire();
    cfg_mm(C::cb_xm, C::cb_gu, C::cb_h);
    mm_init_f<MathFidelity::HiFi2>(C::cb_xm, C::cb_gu);
    for (uint32_t k0 = 0; k0 < KT; k0 += KB) {
        cb_wait_front(C::cb_gu, BT);
        for (uint32_t kk = 0; kk < KB; kk++) {
            mm_f<MathFidelity::HiFi2>(C::cb_xm, C::cb_gu, k0 + kk, 2 * kk, 0);
            mm_f<MathFidelity::HiFi2>(C::cb_xm, C::cb_gu, k0 + kk, 2 * kk + 1, 1);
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
        mm_init_f<MathFidelity::HiFi2>(C::cb_hx, C::cb_dn);
        for (uint32_t k = 0; k < 8; k++) {
            for (uint32_t i = 0; i < 4; i++) {
                mm_f<MathFidelity::HiFi2>(C::cb_hx, C::cb_dn, k, k * 8 + 4 * p + i, i);
            }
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
    const uint32_t n = n_items(U, r, R);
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
