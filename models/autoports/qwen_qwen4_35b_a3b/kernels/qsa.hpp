// SPDX-License-Identifier: Apache-2.0
// QSA (sparse full attention) decode core, per chip: 8 local q heads, 1 kv head (head_dim 256), replicated indexer
// (4 heads x 128). One user per group of G attention cores; inside a group, page p of the user's context belongs
// to core p % G. Layout conventions ("heads in rows"): a user's q / gate / o are 8 tiles [8 heads (rows 0..7) x 32
// dims]; the indexer q is 4 tiles [4 heads x 32]; single vectors (k, v, raw key, compressed key) sit in row 0.
//
// Per core (TRISC):
//   prep    q = rope(rmsnorm_1p(q)) / 16, iq = rope(rmsnorm_1p(iq)) / sqrt(128); tail owner also k (norm+rope) and,
//           when a 4-token group completes, the compressed key (mean of the 4 raw keys -> norm -> rope at 4g)
//   scores  s_b = sum_h relu(iq_h . C_b) for the owned pages (2 pages = 32 compressed keys per tile)
//   attn    flash-decode over the core's selected 32-token chunks (S = q K^T + bias, online max/sum, O = P V)
//   final   rescale by exp(m - M) with the group max M; the leader folds the G partials (matmul with a fold
//           matrix), divides by the sum and applies sigmoid(gate).
#pragma once
#include "common.hpp"
#if defined(TRISC)
#include "api/compute/reduce.h"
#include "api/compute/binary_max_min.h"
#include "api/compute/eltwise_unary/relu.h"
#endif

namespace q4::qsa {

// constant tiles (bf16) in cb_qc
constexpr uint32_t QC_E0 = 0;     // ones in column 0: X @ E0 -> row sums in column 0; E0 @ B -> row 0 of B on all rows
constexpr uint32_t QC_F = 1;      // fold: F[i, 8k + i] = 1 (i < 8, k < 4)
constexpr uint32_t QC_ONE = 2;    // all ones (reduce scaler)
constexpr uint32_t QC_SUM4 = 3;   // row 0: ones in columns 0..3
constexpr uint32_t QC_MEAN4 = 4;  // row 0: 0.25 in columns 0..3
constexpr uint32_t NQC = 5;

constexpr uint32_t INVALID_KEY = 0xFFFFFFFFu;
constexpr uint32_t TOPK = 512;  // idx_budget / idx_ratio

// control words (uint32) in cb_ctl tile 0, written by NCRISC, read by TRISC
enum : uint32_t { C_VALID = 0, C_SPARSE, C_NPAIRS, C_TAIL, C_COMP, C_LEADER, C_NT, C_NCH };

#if defined(TRISC)
// row-wise inverse RMS of nt tiles: r[:,0] = rsqrt(mean * sum_cols(x^2) + eps) * post  (fp32 scratch cb_sq)
__attribute__((noinline)) void rnorm(
    uint32_t cb_in,
    uint32_t nt,
    uint32_t cb_qc,
    uint32_t cb_sq,
    uint32_t cb_r,
    uint32_t mean_bits,
    uint32_t eps_bits,
    uint32_t post_bits) {
    cb_reserve_back(cb_sq, nt);
    cfg_bin(cb_in, cb_in, cb_sq);
    mul_init(cb_in, cb_in);
    for (uint32_t t = 0; t < nt; t++) {
        tile_regs_acquire();
        mul_tiles(cb_in, cb_in, t, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_sq, t);
        tile_regs_release();
    }
    cb_push_back(cb_sq, nt);
    cb_wait_front(cb_sq, nt);
    cb_reserve_back(cb_r, 1);
    cfg_mm(cb_sq, cb_qc, cb_r);
    matmul_init(cb_sq, cb_qc);
    tile_regs_acquire();
    for (uint32_t t = 0; t < nt; t++) {
        matmul_tiles(cb_sq, cb_qc, t, QC_E0, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, mean_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    if (post_bits) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, post_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_r, 0);
    tile_regs_release();
    cb_push_back(cb_r, 1);
    cb_pop_front(cb_sq, nt);
}

// out = rope(x * r[col] * w[row]) over nt tiles; rope on tiles 0, 1 with cos = cs[c0], sin = cs[c0 + 1] (row 0).
// cb_in (nt) is popped; cb_out gets nt tiles pushed.
__attribute__((noinline)) void norm_rope(
    uint32_t cb_in,
    uint32_t nt,
    uint32_t cb_w,
    uint32_t w0,
    uint32_t cb_cs,
    uint32_t c0,
    uint32_t cb_qc,
    uint32_t cb_sq,
    uint32_t cb_r,
    uint32_t cb_tmp,
    uint32_t cb_out,
    uint32_t mean_bits,
    uint32_t eps_bits,
    uint32_t post_bits) {
    cb_wait_front(cb_in, nt);
    rnorm(cb_in, nt, cb_qc, cb_sq, cb_r, mean_bits, eps_bits, post_bits);
    cb_wait_front(cb_r, 1);
    // tmp = x * r (bcast cols); then out-ish = tmp * w (bcast rows) back into tmp (second half of the CB)
    cb_reserve_back(cb_tmp, nt);
    cfg_bin(cb_in, cb_r, cb_tmp);
    mul_bcast_cols_init(cb_in, cb_r);
    for (uint32_t t = 0; t < nt; t++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_in, cb_r, t, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_tmp, t);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, nt);
    cb_pop_front(cb_r, 1);
    cb_pop_front(cb_in, nt);
    cb_wait_front(cb_tmp, nt);
    cb_reserve_back(cb_tmp, nt);  // cb_tmp holds 2 * nt tiles
    cfg_bin(cb_tmp, cb_w, cb_tmp);
    mul_bcast_rows_init(cb_tmp, cb_w);
    for (uint32_t t = 0; t < nt; t++) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_tmp, cb_w, t, w0 + t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_tmp, t);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, nt);
    cb_pop_front(cb_tmp, nt);
    cb_wait_front(cb_tmp, nt);
    // rope as a matmul with the per-position rotation tiles cs[c0 + 2k + j] (out_j = sum_k n_k @ R_kj):
    // R00 = R11 = diag(cos), R01 = diag(sin), R10 = -diag(sin)
    cb_reserve_back(cb_out, nt);
    cfg_mm(cb_tmp, cb_cs, cb_out);
    matmul_init(cb_tmp, cb_cs);
    for (uint32_t j = 0; j < 2; j++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 2; k++) {
            matmul_tiles(cb_tmp, cb_cs, k, c0 + 2 * k + j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out, j);
        tile_regs_release();
    }
    cfg_un(cb_tmp, cb_out);
    copy_init(cb_tmp);
    for (uint32_t t = 2; t < nt; t++) {
        tile_regs_acquire();
        copy_tile(cb_tmp, t, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out, t);
        tile_regs_release();
    }
    cb_push_back(cb_out, nt);
    cb_pop_front(cb_tmp, nt);
}

// compressed-key pre-norm: out[d] = MEAN4 @ raw[d] (row 0 = mean of raw rows 0..3), d < 4
__attribute__((noinline)) void comp_mean(uint32_t cb_raw, uint32_t cb_qc, uint32_t cb_out) {
    cb_wait_front(cb_raw, 4);
    cb_reserve_back(cb_out, 4);
    cfg_mm(cb_qc, cb_raw, cb_out);
    matmul_init(cb_qc, cb_raw);
    for (uint32_t d = 0; d < 4; d++) {
        tile_regs_acquire();
        matmul_tiles(cb_qc, cb_raw, QC_MEAN4, d, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out, d);
        tile_regs_release();
    }
    cb_push_back(cb_out, 4);
    cb_pop_front(cb_raw, 4);
}

// indexer scores for npairs tiles of 32 compressed keys: sc row 0 = sum_h relu(iq_h . C_key)
__attribute__((noinline)) void scores(
    uint32_t cb_iq, uint32_t cb_c, uint32_t cb_qc, uint32_t cb_s1, uint32_t cb_sc, uint32_t npairs) {
    cb_wait_front(cb_iq, 4);
    for (uint32_t p = 0; p < npairs; p++) {
        cb_wait_front(cb_c, 4);
        cb_reserve_back(cb_s1, 1);
        tile_regs_acquire();
        cfg_mm(cb_iq, cb_c, cb_s1);
        matmul_init(cb_iq, cb_c, 1);
        for (uint32_t d = 0; d < 4; d++) {
            matmul_tiles(cb_iq, cb_c, d, d, 0);
        }
        relu_tile_init();
        relu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_s1, 0);
        tile_regs_release();
        cb_push_back(cb_s1, 1);
        cb_pop_front(cb_c, 4);
        cb_wait_front(cb_s1, 1);
        cb_reserve_back(cb_sc, 1);
        tile_regs_acquire();
        cfg_mm(cb_qc, cb_s1, cb_sc);
        matmul_init(cb_qc, cb_s1);
        matmul_tiles(cb_qc, cb_s1, QC_SUM4, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_sc, 0);
        tile_regs_release();
        cb_push_back(cb_sc, 1);
        cb_pop_front(cb_s1, 1);
    }
}

// flash-decode over nch chunks. q: 8 fp32 tiles (pre-scaled by 1/16). Per chunk: k 8 bf16 tiles, bias 1 bf16 tile
// (row 0: 0 / -9984 per token (exp underflows to 0; larger magnitudes break the SFPU exp range reduction)), v 8 bf16
// tiles. State: cb_m (fp32, 2 slots), cb_l (2), cb_o (16): new values are pushed after the old ones, then the old ones
// popped. Leaves 1 m, 1 l, 8 o tiles in front.
#ifndef QSA_ATTN_FID
#define QSA_ATTN_FID 4
#endif
#ifndef QSA_FOLD_FID
#define QSA_FOLD_FID 4
#endif
// matmul with a per-call math fidelity (the API's matmul_* use the program-wide MATH_FIDELITY)
template <int FID>
ALWI void mm_init_fid(uint32_t in0, uint32_t in1, uint32_t transpose = 0) {
    MATH((llk_math_matmul_init<static_cast<MathFidelity>(FID), MM_THROTTLE>(in0, in1, transpose)));
    UNPACK((llk_unpack_AB_matmul_init(in0, in1, transpose)));
}
template <int FID>
ALWI void mm_tile_fid(uint32_t in0, uint32_t in1, uint32_t i0, uint32_t i1, uint32_t dst) {
    UNPACK((llk_unpack_AB_matmul(in0, in1, i0, i1)));
    MATH((llk_math_matmul<static_cast<MathFidelity>(FID), MM_THROTTLE>(dst)));
}

__attribute__((noinline)) void attn(
    uint32_t cb_q,
    uint32_t cb_k,
    uint32_t cb_b,
    uint32_t cb_v,
    uint32_t cb_qc,
    uint32_t cb_s,
    uint32_t cb_p,
    uint32_t cb_al,
    uint32_t cb_m,
    uint32_t cb_l,
    uint32_t cb_o,
    uint32_t cb_mn,
    uint32_t nch) {
    // cb_mn: 1-tile staging of the new running max (tile indices do not wrap around a CB ring, so the new m is
    // never read at front + 1 of cb_m)
    cb_wait_front(cb_q, 8);
    for (uint32_t c = 0; c < nch; c++) {
        const bool first = c == 0;
#if QSA_XNOCOMP
        if (!first) {  // bound experiment (wrong results): chunk loop without the attention math
            cb_wait_front(cb_k, 8);
            cb_wait_front(cb_b, 1);
            cb_pop_front(cb_k, 8);
            cb_pop_front(cb_b, 1);
            cb_wait_front(cb_v, 8);
            cb_pop_front(cb_v, 8);
            continue;
        }
#endif
        // S = q K^T + bias
        cb_wait_front(cb_k, 8);
        cb_wait_front(cb_b, 1);
        cb_reserve_back(cb_s, 1);
        tile_regs_acquire();
        cfg_mm(cb_q, cb_k, cb_s);
        mm_init_fid<QSA_ATTN_FID>(cb_q, cb_k, 1);
        for (uint32_t d = 0; d < 8; d++) {
            mm_tile_fid<QSA_ATTN_FID>(cb_q, cb_k, d, d, 0);
        }
        cfg_mm(cb_qc, cb_b, cb_s);
        matmul_init(cb_qc, cb_b);
        matmul_tiles(cb_qc, cb_b, QC_E0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_s, 0);
        tile_regs_release();
        cb_push_back(cb_s, 1);
        cb_pop_front(cb_k, 8);
        cb_pop_front(cb_b, 1);
        cb_wait_front(cb_s, 1);
        // m_new = max(m_old, rowmax(S)) -> cb_mn
        cb_reserve_back(cb_mn, 1);
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_qc);
        pack_reconfig_data_format(cb_mn);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_qc, cb_mn);
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_qc, 0, QC_ONE, 0);
        if (!first) {  // running max (old max in column 0, zeros elsewhere: m >= 0, only a stabilizer)
            reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_m, cb_qc, 0, QC_ONE, 0);
        }
        reduce_uninit();
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_mn, 0);
        tile_regs_release();
        cb_push_back(cb_mn, 1);
        cb_wait_front(cb_mn, 1);
        // P = exp(S - m_new)
        cb_reserve_back(cb_p, 1);
        tile_regs_acquire();
        cfg_bin(cb_s, cb_mn, cb_p);
        sub_bcast_cols_init(cb_s, cb_mn);
        sub_tiles_bcast_cols(cb_s, cb_mn, 0, 0, 0);
        exp_tile_init();
        exp_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_p, 0);
        tile_regs_release();
        cb_push_back(cb_p, 1);
        cb_pop_front(cb_s, 1);
        if (!first) {  // alpha = exp(m_old - m_new)
            cb_reserve_back(cb_al, 1);
            tile_regs_acquire();
            cfg_bin(cb_m, cb_mn, cb_al);
            sub_init(cb_m, cb_mn);
            sub_tiles(cb_m, cb_mn, 0, 0, 0);
            exp_tile_init();
            exp_tile(0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_al, 0);
            tile_regs_release();
            cb_push_back(cb_al, 1);
            cb_wait_front(cb_al, 1);
            cb_pop_front(cb_m, 1);
        }
        // m <- m_new
        cb_reserve_back(cb_m, 1);
        tile_regs_acquire();
        cfg_un(cb_mn, cb_m);
        copy_init(cb_mn);
        copy_tile(cb_mn, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_m, 0);
        tile_regs_release();
        cb_push_back(cb_m, 1);
        cb_pop_front(cb_mn, 1);
        cb_wait_front(cb_p, 1);
        // l_new = alpha * l_old + P @ E0
        cb_reserve_back(cb_l, 1);
        tile_regs_acquire();
        if (!first) {
            cfg_bin(cb_al, cb_l, cb_l);
            mul_init(cb_al, cb_l);
            mul_tiles(cb_al, cb_l, 0, 0, 0);
        }
        cfg_mm(cb_p, cb_qc, cb_l);
        matmul_init(cb_p, cb_qc);
        matmul_tiles(cb_p, cb_qc, 0, QC_E0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_l, 0);
        tile_regs_release();
        cb_push_back(cb_l, 1);
        // O_new[d] = alpha * O_old[d] + P @ V[d], 4 tiles per DEST half (one init pair per 4 tiles, not per tile)
        cb_wait_front(cb_v, 8);
        cb_reserve_back(cb_o, 8);
        for (uint32_t g = 0; g < 8; g += 4) {
            tile_regs_acquire();
            if (!first) {
                cfg_bin(cb_o, cb_al, cb_o);
                mul_bcast_cols_init(cb_o, cb_al);
                for (uint32_t k = 0; k < 4; k++) {
                    mul_tiles_bcast_cols(cb_o, cb_al, g + k, 0, k);
                }
            }
            cfg_mm(cb_p, cb_v, cb_o);
            mm_init_fid<QSA_ATTN_FID>(cb_p, cb_v);
            for (uint32_t k = 0; k < 4; k++) {
                mm_tile_fid<QSA_ATTN_FID>(cb_p, cb_v, 0, g + k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; k++) {
                pack_to(k, cb_o, g + k);
            }
            tile_regs_release();
        }
        cb_push_back(cb_o, 8);
        cb_pop_front(cb_v, 8);
        cb_pop_front(cb_p, 1);
        if (!first) {
            cb_pop_front(cb_al, 1);
            cb_pop_front(cb_l, 1);
            cb_pop_front(cb_o, 8);
        }
    }
}

// copy tile 0 of cb_in to cb_out (format conversion)
__attribute__((noinline)) void copy1(uint32_t cb_in, uint32_t i, uint32_t cb_out) {
    cb_reserve_back(cb_out, 1);
    tile_regs_acquire();
    cfg_un(cb_in, cb_out);
    copy_init(cb_in);
    copy_tile(cb_in, i, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_out, 0);
    tile_regs_release();
    cb_push_back(cb_out, 1);
}

// rescale by sc = exp(m - M): ob[d] = o[d] * sc (d < 8), ob[8] = l * sc (bf16, 9 tiles)
__attribute__((noinline)) void rescale(
    uint32_t cb_m, uint32_t cb_l, uint32_t cb_o, uint32_t cb_M, uint32_t cb_al, uint32_t cb_ob) {
    cb_wait_front(cb_M, 1);
    cb_reserve_back(cb_al, 1);
    tile_regs_acquire();
    cfg_bin(cb_m, cb_M, cb_al);
    sub_init(cb_m, cb_M);
    sub_tiles(cb_m, cb_M, 0, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_al, 0);
    tile_regs_release();
    cb_push_back(cb_al, 1);
    cb_wait_front(cb_al, 1);
    cb_reserve_back(cb_ob, 9);
    cfg_bin(cb_o, cb_al, cb_ob);
    mul_bcast_cols_init(cb_o, cb_al);
    for (uint32_t d = 0; d < 8; d++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_o, cb_al, d, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_ob, d);
        tile_regs_release();
    }
    tile_regs_acquire();
    cfg_bin(cb_l, cb_al, cb_ob);
    mul_init(cb_l, cb_al);
    mul_tiles(cb_l, cb_al, 0, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_ob, 8);
    tile_regs_release();
    cb_push_back(cb_ob, 9);
    cb_pop_front(cb_al, 1);
}

// leader: L = sum_t F @ xo[t*9 + 8]; out[d] = (sum_t F @ xo[t*9 + d]) / L * sigmoid(gate[d])  (bf16 out)
#ifndef QSA_FOLD_BATCH
#define QSA_FOLD_BATCH 1
#endif
// QSA_FOLD_BLK: the fold's 4-tile batches as 1x4 block matmuls (needs QSA_FOLD_BATCH)
#ifndef QSA_FOLD_BLK
#define QSA_FOLD_BLK 0
#endif
__attribute__((noinline)) void fold(
    uint32_t cb_xo,
    uint32_t cb_g,
    uint32_t g0,
    uint32_t cb_qc,
    uint32_t cb_rl,
    uint32_t cb_t,
    uint32_t cb_out,
    uint32_t nt) {
    cb_wait_front(cb_xo, nt * 9);
    cb_wait_front(cb_g, g0 + 8);
    cb_reserve_back(cb_rl, 1);
    tile_regs_acquire();
    cfg_mm(cb_qc, cb_xo, cb_rl);
    mm_init_fid<QSA_FOLD_FID>(cb_qc, cb_xo);
    for (uint32_t t = 0; t < nt; t++) {
        mm_tile_fid<QSA_FOLD_FID>(cb_qc, cb_xo, QC_F, t * 9 + 8, 0);
    }
    recip_tile_init();
    recip_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_rl, 0);
    tile_regs_release();
    cb_push_back(cb_rl, 1);
    cb_wait_front(cb_rl, 1);
    cb_reserve_back(cb_out, 8);
#if QSA_FOLD_BATCH
    // 4 output tiles per DEST batch: one matmul init per batch, then the 1/L, sigmoid(gate) products 2 tiles at a
    // time (dst 0, 2 values; 1, 3 gates), each op initialised once per pair. Same arithmetic as the per-tile loop.
    for (uint32_t d0 = 0; d0 < 8; d0 += 4) {
        cb_reserve_back(cb_t, 4);
        tile_regs_acquire();
        cfg_mm(cb_qc, cb_xo, cb_t);
#if QSA_FOLD_BLK
        // one 1x4 block matmul per tile-set: F (srcB) unpacked once for the 4 output tiles; per output tile the same
        // F @ xo products accumulated over t in the same order as the per-tile loop
        static_assert(QSA_FOLD_FID == 4, "QSA_FOLD_BLK uses the kernel fidelity (HiFi4)");
        matmul_block_init(cb_qc, cb_xo, 0, 4, 1, 1);
        for (uint32_t t = 0; t < nt; t++) {
            matmul_block(cb_qc, cb_xo, QC_F, t * 9 + d0, 0, 0, 4, 1, 1);
        }
#else
        mm_init_fid<QSA_FOLD_FID>(cb_qc, cb_xo);
        for (uint32_t dd = 0; dd < 4; dd++) {
            for (uint32_t t = 0; t < nt; t++) {
                mm_tile_fid<QSA_FOLD_FID>(cb_qc, cb_xo, QC_F, t * 9 + d0 + dd, dd);
            }
        }
#endif
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t dd = 0; dd < 4; dd++) {
            pack_to(dd, cb_t, dd);
        }
        tile_regs_release();
        cb_push_back(cb_t, 4);
        cb_wait_front(cb_t, 4);
        for (uint32_t h = 0; h < 4; h += 2) {
            tile_regs_acquire();
            cfg_bin(cb_t, cb_rl, cb_out);
            mul_bcast_cols_init(cb_t, cb_rl);
            mul_tiles_bcast_cols(cb_t, cb_rl, h, 0, 0);
            mul_tiles_bcast_cols(cb_t, cb_rl, h + 1, 0, 2);
            cfg_un(cb_g, cb_out);
            copy_init(cb_g);
            copy_tile(cb_g, g0 + d0 + h, 1);
            copy_tile(cb_g, g0 + d0 + h + 1, 3);
            sigmoid_tile_init();
            sigmoid_tile(1);
            sigmoid_tile(3);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            mul_binary_tile(2, 3, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_out, d0 + h);
            pack_to(2, cb_out, d0 + h + 1);
            tile_regs_release();
        }
        cb_pop_front(cb_t, 4);
    }
#else
    for (uint32_t d = 0; d < 8; d++) {
        cb_reserve_back(cb_t, 1);
        tile_regs_acquire();
        cfg_mm(cb_qc, cb_xo, cb_t);
        mm_init_fid<QSA_FOLD_FID>(cb_qc, cb_xo);
        for (uint32_t t = 0; t < nt; t++) {
            mm_tile_fid<QSA_FOLD_FID>(cb_qc, cb_xo, QC_F, t * 9 + d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_t, 0);
        tile_regs_release();
        cb_push_back(cb_t, 1);
        cb_wait_front(cb_t, 1);
        tile_regs_acquire();
        cfg_bin(cb_t, cb_rl, cb_out);
        mul_bcast_cols_init(cb_t, cb_rl);
        mul_tiles_bcast_cols(cb_t, cb_rl, 0, 0, 0);
        cfg_un(cb_g, cb_out);
        copy_init(cb_g);
        copy_tile(cb_g, g0 + d, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out, d);
        tile_regs_release();
        cb_pop_front(cb_t, 1);
    }
#endif
    cb_push_back(cb_out, 8);
}
#endif

#if defined(DM)
// byte offset of row r (columns 0..15) inside a tile; columns 16..31 are at + face bytes
FORCE_INLINE uint32_t row_off32(uint32_t r) { return (r < 16 ? 0 : 2048) + (r & 15) * 64; }
FORCE_INLINE uint32_t row_off16(uint32_t r) { return (r < 16 ? 0 : 1024) + (r & 15) * 32; }

// fp32 -> bf16 round-to-nearest-even
FORCE_INLINE uint16_t bf16_rne(uint32_t b) { return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16); }

// zero n bytes (multiple of 64) of local L1 from the hardware zero region
FORCE_INLINE void zero_l1(uint32_t addr, uint32_t n) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    while (n) {
        const uint32_t c = n < MEM_ZEROS_SIZE ? n : MEM_ZEROS_SIZE;
        noc_async_read(z, addr, c);
        addr += c;
        n -= c;
    }
}

// order-preserving map of fp32 bits to uint32 (for max over floats on the RISC)
FORCE_INLINE uint32_t fkey(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
#endif

}  // namespace q4::qsa
