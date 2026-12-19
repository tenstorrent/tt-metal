// SPDX-License-Identifier: Apache-2.0
// Gated DeltaNet decode core: one core per local v-head h (k-head h/2). Batched over user rows of 32-row tiles.
//
//   x (pre-conv projection columns): q 4 | k 4 | v 4 | z 4 | ba 1   (bf16, rows = users = state slots)
//   conv:  y_c = silu(sum_{i<3} cs[i][c] * w_i[c] + x_c * w_3[c])        (cs: 3 previous inputs, oldest first)
//   q = l2norm(y_q) / sqrt(128), k = l2norm(y_k), v = y_v
//   beta = sigmoid(b_h), g = -exp(A_log_h) * softplus(a_h + dt_h)
//   per user b (own fp32 state S_b [128,128] = 16 tiles):
//     vread = exp(g_b) * (k_b . S_b); u = beta_b (v_b - vread); S_b' = exp(g_b) S_b + k_b^T u; o_b = q_b . S_b'
//   out = rmsnorm(o) * w_norm * sigmoid(z)
//
// The state never passes the FPU source registers: S is unpacked straight to DST (UnpackToDestFp32), the decay
// multiply runs on the SFPU in fp32, the rank-1 update accumulates onto DST (same scheme as ttnn's exact-state
// fused_recurrent_gated_delta_rule). FPU reads of S (k.S) use an fp32 view copy (TF32 on read only).
// Per-user rows are moved to row 0 with selector matmuls (Q32_b @ X) and back with (P32_b @ o0).
#pragma once
#include "common.hpp"

// Optional compute-side timestamps: the including kernel defines Q4_TS(i) (see gdn_layer.cpp); no-op otherwise.
#ifndef Q4_TS
#define Q4_TS(i)
#endif

namespace q4::gdn {

constexpr uint32_t NX = 17;  // x tiles: q4 k4 v4 z4 ba1
constexpr uint32_t NC = 12;  // conv channel tiles (q, k, v)
constexpr uint32_t DST_N = 4;

// const tile indices (see tt/fused/common.py const_tiles)
constexpr uint32_t C_E0 = 0, C_P32 = 12, C_Q32 = 44, C_R32 = 76;  // R32_b: 1 at [1,b] (row b -> row 1)

#if defined(TRISC)
// ---- small helpers ----------------------------------------------------------------------------------------
// out[i] = A_tile(in0, ia) @ B(in1, ib0 + i), i < n -> cb_o slots o0 + i
ALWI void mm_row(uint32_t in0, uint32_t ia, uint32_t in1, uint32_t ib0, uint32_t n, uint32_t cb_o, uint32_t o0) {
    cfg_mm(in0, in1, cb_o);
    matmul_init(in0, in1);
    for (uint32_t i = 0; i < n; i++) {
        tile_regs_acquire();
        matmul_tiles(in0, in1, ia, ib0 + i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_o, o0 + i);
        tile_regs_release();
    }
}

// conv + silu for 12 channel tiles -> cb_y (fp32, one-shot)
template <uint32_t cb_x, uint32_t cb_cs, uint32_t cb_cw, uint32_t cb_y>
ALWI void conv() {
    cb_wait_front(cb_x, NX);
    cb_wait_front(cb_cs, 3 * NC);
    cb_wait_front(cb_cw, 4 * NC);
    cb_reserve_back(cb_y, NC);
    for (uint32_t c = 0; c < NC; c++) {
        tile_regs_acquire();
        cfg_bin(cb_cs, cb_cw, cb_y);
        mul_bcast_rows_init(cb_cs, cb_cw);
        for (uint32_t i = 0; i < 3; i++) {
            mul_tiles_bcast_rows(cb_cs, cb_cw, i * NC + c, i * NC + c, i);
        }
        cfg_bin(cb_x, cb_cw, cb_y);
        mul_bcast_rows_init(cb_x, cb_cw);
        mul_tiles_bcast_rows(cb_x, cb_cw, c, 3 * NC + c, 3);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
        silu_tile_init();
        silu_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_y, c);
        tile_regs_release();
    }
    cb_push_back(cb_y, NC);
}

// row-wise inverse norm of 4 tiles [in0 + 0..3]: r[:,0] = rsqrt(scale_sum * sum_cols(x^2) + eps) * post
// sq: scratch fp32 (4 tiles, one-shot region at sq0), out tile -> cb_r slot ro
template <uint32_t NB = 0>
ALWI void row_rnorm(
    uint32_t cb_in,
    uint32_t in0,
    uint32_t cb_cst,
    uint32_t cb_sq,
    uint32_t sq0,
    uint32_t cb_r,
    uint32_t ro,
    uint32_t mean_bits,
    uint32_t eps_bits,
    uint32_t post_bits) {
    cfg_bin(cb_in, cb_in, cb_sq);
    mul_init(cb_in, cb_in);
    if constexpr (NB) {  // GDN_NORM_BATCH: the 4 squares in one DST batch (same ops, one handshake)
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) {
            mul_tiles(cb_in, cb_in, in0 + t, in0 + t, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; t++) {
            pack_to(t, cb_sq, sq0 + t);
        }
        tile_regs_release();
    } else {
        for (uint32_t t = 0; t < 4; t++) {
            tile_regs_acquire();
            mul_tiles(cb_in, cb_in, in0 + t, in0 + t, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_sq, sq0 + t);
            tile_regs_release();
        }
    }
    cb_push_back(cb_sq, 4);
    cb_wait_front(cb_sq, 4);
    cfg_mm(cb_sq, cb_cst, cb_r);
    matmul_init(cb_sq, cb_cst);
    tile_regs_acquire();
    for (uint32_t t = 0; t < 4; t++) {
        matmul_tiles(cb_sq, cb_cst, t, C_E0, 0);  // sum_k sq[r,k] * 1 -> every column (E_0 has ones in col 0)
    }
    binop_with_scalar_tile_init();
    if (mean_bits) {
        mul_unary_tile(0, mean_bits);
    }
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    if (post_bits) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, post_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_r, ro);
    tile_regs_release();
    cb_pop_front(cb_sq, 4);
}

// out[o0+t] = in[in0+t] * r[ri][:,0]  (t < 4)
template <uint32_t NB = 0>
ALWI void scale_rows(uint32_t cb_in, uint32_t in0, uint32_t cb_r, uint32_t ri, uint32_t cb_o, uint32_t o0) {
    cfg_bin(cb_in, cb_r, cb_o);
    mul_bcast_cols_init(cb_in, cb_r);
    if constexpr (NB) {
        tile_regs_acquire();
        for (uint32_t t = 0; t < 4; t++) {
            mul_tiles_bcast_cols(cb_in, cb_r, in0 + t, ri, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < 4; t++) {
            pack_to(t, cb_o, o0 + t);
        }
        tile_regs_release();
        return;
    }
    for (uint32_t t = 0; t < 4; t++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_in, cb_r, in0 + t, ri, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_o, o0 + t);
        tile_regs_release();
    }
}

// q,k l2norm (q also * 128^-0.5) -> cb_qk (8 tiles fp32 one-shot)
template <uint32_t cb_y, uint32_t cb_cst, uint32_t cb_sq, uint32_t cb_rn, uint32_t cb_qk, uint32_t NB = 0>
ALWI void qk_norm(uint32_t eps_bits) {
    cb_wait_front(cb_cst, 1);
    cb_reserve_back(cb_rn, 2);
    cb_reserve_back(cb_sq, 4);
    row_rnorm<NB>(cb_y, 0, cb_cst, cb_sq, 0, cb_rn, 0, 0, eps_bits, 0x3db504f3u /* 1/sqrt(128) */);
    cb_reserve_back(cb_sq, 4);
    row_rnorm<NB>(cb_y, 4, cb_cst, cb_sq, 0, cb_rn, 1, 0, eps_bits, 0);
    cb_push_back(cb_rn, 2);
    cb_wait_front(cb_rn, 2);
    cb_reserve_back(cb_qk, 8);
    scale_rows<NB>(cb_y, 0, cb_rn, 0, cb_qk, 0);
    scale_rows<NB>(cb_y, 4, cb_rn, 1, cb_qk, 4);
    cb_push_back(cb_qk, 8);
    cb_pop_front(cb_rn, 2);
}

// gate columns: gb tile slot 0 col0 = g (log decay) per user row, slot 1 col0 = beta per user row.
// adt: fp32 tiles [0] dt (row0, cols 16..31), [1] -exp(A_log) (row0, cols 16..31)
template <uint32_t cb_x, uint32_t cb_adt, uint32_t cb_cst, uint32_t cb_t, uint32_t cb_gb, uint32_t BA = NX - 1>
ALWI void gates(uint32_t h) {
    // cb_t (3 tiles, one-shot): [0] softplus(ba + dt), [1] sigmoid(ba), [2] g = negA * [0]
    cb_wait_front(cb_adt, 2);
    cb_reserve_back(cb_t, 3);
    cfg_bin(cb_x, cb_adt, cb_t);
    add_bcast_rows_init(cb_x, cb_adt);
    tile_regs_acquire();
    add_tiles_bcast_rows(cb_x, cb_adt, BA, 0, 0);
    softplus_tile_init();
    softplus_tile(0, 0x3f800000u, 0x3f800000u, 0x41a00000u);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_t, 0);
    tile_regs_release();
    cfg_un(cb_x, cb_t);
    copy_init(cb_x);
    tile_regs_acquire();
    copy_tile(cb_x, BA, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_t, 1);
    tile_regs_release();
    cb_push_back(cb_t, 2);
    cb_wait_front(cb_t, 2);
    cfg_bin(cb_t, cb_adt, cb_t);
    mul_bcast_rows_init(cb_t, cb_adt);
    tile_regs_acquire();
    mul_tiles_bcast_rows(cb_t, cb_adt, 0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_t, 0);  // relative to the write pointer: absolute slot 2
    tile_regs_release();
    cb_push_back(cb_t, 1);
    cb_wait_front(cb_t, 3);
    // gb0 = g @ P32_{16+h} (log-decay column), gb1 = sigmoid(ba) @ P32_h (beta column)
    cb_reserve_back(cb_gb, 2);
    cfg_mm(cb_t, cb_cst, cb_gb);
    matmul_init(cb_t, cb_cst);
    tile_regs_acquire();
    matmul_tiles(cb_t, cb_cst, 2, C_P32 + 16 + h, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_gb, 0);
    tile_regs_release();
    tile_regs_acquire();
    matmul_tiles(cb_t, cb_cst, 1, C_P32 + h, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_gb, 1);
    tile_regs_release();
    cb_push_back(cb_gb, 2);
}

// per-user recurrence. FIFO CBs (push/pop per user): S (16, exact), sv (16 view), u4 scratch CBs.
// cb_qkv0: 12 tiles (q0 4, k0 4, v0 4) row-0 extracted; cb_sc: 2 tiles (dec col0 all rows, beta at [0,0]);
// cb_dt: 1 tile helper; cb_vr, cb_u, cb_kc: 4 each; cb_sn: 16 new state (exact, written back by BRISC);
// cb_o0: 4; cb_O: FIFO 8 accumulated output rows.
template <
    uint32_t cb_qk,
    uint32_t cb_y,
    uint32_t cb_cst,
    uint32_t cb_gb,
    uint32_t cb_qkv0,
    uint32_t cb_t1,
    uint32_t cb_sc,
    uint32_t cb_S,
    uint32_t cb_sv,
    uint32_t cb_vr,
    uint32_t cb_u,
    uint32_t cb_kc,
    uint32_t cb_sn,
    uint32_t cb_snv,
    uint32_t cb_o0,
    uint32_t cb_O>
ALWI void user_step(uint32_t b, bool first) {
    if (b == 0) {
        Q4_TS(21);
    }
    // 1. row extraction q0,k0 (from qk) and v0 (from y[8..11])
    cb_reserve_back(cb_qkv0, 12);
    mm_row(cb_cst, C_Q32 + b, cb_qk, 0, 8, cb_qkv0, 0);
    mm_row(cb_cst, C_Q32 + b, cb_y, 8, 4, cb_qkv0, 8);
    cb_push_back(cb_qkv0, 12);
    if (b == 0) {
        Q4_TS(22);
    }
    // 2. scalars: t1 = Q32_b @ gb (row 0 = [g_b, beta_b, ...] in cols 0 of slots), then dec = exp(E0 @ t1[g])
    cb_reserve_back(cb_t1, 2);
    mm_row(cb_cst, C_Q32 + b, cb_gb, 0, 2, cb_t1, 0);
    cb_push_back(cb_t1, 2);
    cb_wait_front(cb_t1, 2);
    cb_reserve_back(cb_sc, 2);
    cfg_mm(cb_cst, cb_t1, cb_sc);
    matmul_init(cb_cst, cb_t1);
    tile_regs_acquire();
    matmul_tiles(cb_cst, cb_t1, C_E0, 0, 0);  // every row r: [r,c] = t1[0,c]  -> col0 = g_b
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_sc, 0);
    tile_regs_release();
    cb_push_back(cb_sc, 1);
    // beta tile = t1[1] (beta at [0,0]); copy so it lives in a plain CB
    cfg_un(cb_t1, cb_sc);
    copy_init(cb_t1);
    tile_regs_acquire();
    copy_tile(cb_t1, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_sc);
    tile_regs_release();
    cb_push_back(cb_sc, 1);
    cb_pop_front(cb_t1, 2);
    cb_wait_front(cb_sc, 2);
    cb_wait_front(cb_qkv0, 12);

    if (b == 0) {
        Q4_TS(23);
    }
    // 3. state view
    cb_wait_front(cb_S, 16);
    cb_reserve_back(cb_sv, 16);
    cfg_un(cb_S, cb_sv);
    copy_init(cb_S);
    for (uint32_t i0 = 0; i0 < 16; i0 += DST_N) {
        tile_regs_acquire();
        for (uint32_t j = 0; j < DST_N; j++) {
            copy_tile(cb_S, i0 + j, j);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < DST_N; j++) {
            pack_to(j, cb_sv, i0 + j);
        }
        tile_regs_release();
    }
    cb_push_back(cb_sv, 16);
    cb_wait_front(cb_sv, 16);

    if (b == 0) {
        Q4_TS(24);
    }
    // 4. vr = dec * (k0 . S)    k0 = qkv0[4..7]
    cb_reserve_back(cb_vr, 4);
    for (uint32_t n = 0; n < 4; n++) {
        tile_regs_acquire();
        cfg_mm(cb_qkv0, cb_sv, cb_vr);
        matmul_init(cb_qkv0, cb_sv);
        for (uint32_t k = 0; k < 4; k++) {
            matmul_tiles(cb_qkv0, cb_sv, 4 + k, k * 4 + n, 0);
        }
        cfg_un(cb_sc, cb_vr);
        copy_init(cb_sc);
        copy_tile(cb_sc, 0, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_vr, n);
        tile_regs_release();
    }
    cb_push_back(cb_vr, 4);
    cb_pop_front(cb_sv, 16);
    cb_wait_front(cb_vr, 4);

    if (b == 0) {
        Q4_TS(25);
    }
    // 5. u = (v0 - vr) * beta   (beta at [0,0]; only row 0 matters)
    cb_reserve_back(cb_u, 4);
    for (uint32_t n = 0; n < 4; n++) {
        tile_regs_acquire();
        cfg_bin(cb_qkv0, cb_vr, cb_u);
        sub_init(cb_qkv0, cb_vr);
        sub_tiles(cb_qkv0, cb_vr, 8 + n, n, 0);
        cfg_un(cb_sc, cb_u);
        copy_init(cb_sc);
        copy_tile(cb_sc, 1, 1);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 1);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_u, n);
        tile_regs_release();
    }
    cb_push_back(cb_u, 4);
    cb_pop_front(cb_vr, 4);
    cb_wait_front(cb_u, 4);

    if (b == 0) {
        Q4_TS(26);
    }
    // 6. kc = transpose(k0)
    cb_reserve_back(cb_kc, 4);
    cfg_un(cb_qkv0, cb_kc);
    transpose_init(cb_qkv0);
    for (uint32_t k = 0; k < 4; k++) {
        tile_regs_acquire();
        transpose_tile(cb_qkv0, 4 + k, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_kc, k);
        tile_regs_release();
    }
    cb_push_back(cb_kc, 4);
    cb_wait_front(cb_kc, 4);

    if (b == 0) {
        Q4_TS(27);
    }
    // 7. S' = dec * S + kc (x) u   (3 state tiles + dec per DST batch)
    cb_reserve_back(cb_sn, 16);
    cb_reserve_back(cb_snv, 16);
    for (uint32_t mi = 0; mi < 4; mi++) {
        for (uint32_t n0 = 0; n0 < 4; n0 += 3) {
            const uint32_t nn = (4 - n0 < 3) ? (4 - n0) : 3;
            tile_regs_acquire();
            cfg_un(cb_S, cb_sn);
            copy_init(cb_S);
            for (uint32_t j = 0; j < nn; j++) {
                copy_tile(cb_S, mi * 4 + n0 + j, j);
            }
            cfg_un(cb_sc, cb_sn);
            copy_init(cb_sc);
            copy_tile(cb_sc, 0, nn);
            sfpu_mul_bcast_col_init();
            for (uint32_t j = 0; j < nn; j++) {
                sfpu_mul_bcast_col(j, nn);
            }
            cfg_mm(cb_kc, cb_u, cb_sn);
            matmul_init(cb_kc, cb_u);
            for (uint32_t j = 0; j < nn; j++) {
                matmul_tiles(cb_kc, cb_u, mi, n0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nn; j++) {
                pack_to(j, cb_sn, mi * 4 + n0 + j);
                pack_to(j, cb_snv, mi * 4 + n0 + j);
            }
            tile_regs_release();
        }
    }
    cb_push_back(cb_sn, 16);
    cb_push_back(cb_snv, 16);
    cb_pop_front(cb_S, 16);
    cb_pop_front(cb_kc, 4);
    cb_pop_front(cb_u, 4);
    cb_pop_front(cb_sc, 2);
    cb_wait_front(cb_snv, 16);

    if (b == 0) {
        Q4_TS(28);
    }
    // 8. o0 = q0 . S'
    cb_reserve_back(cb_o0, 4);
    cfg_mm(cb_qkv0, cb_snv, cb_o0);
    matmul_init(cb_qkv0, cb_snv);
    for (uint32_t n = 0; n < 4; n++) {
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; k++) {
            matmul_tiles(cb_qkv0, cb_snv, k, k * 4 + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_o0, n);
        tile_regs_release();
    }
    cb_push_back(cb_o0, 4);
    cb_pop_front(cb_qkv0, 12);
    cb_pop_front(cb_snv, 16);
    cb_wait_front(cb_o0, 4);
    // cb_sn (exact copy) is consumed and popped by BRISC (state write-back)

    if (b == 0) {
        Q4_TS(29);
    }
    // 9. O += P32_b @ o0
    if (!first) {
        cb_wait_front(cb_O, 4);
    }
    cb_reserve_back(cb_O, 4);
    for (uint32_t n = 0; n < 4; n++) {
        tile_regs_acquire();
        if (!first) {
            cfg_un(cb_O, cb_O);
            copy_init(cb_O);
            copy_tile(cb_O, n, 0);
        }
        cfg_mm(cb_cst, cb_o0, cb_O);
        matmul_init(cb_cst, cb_o0);
        matmul_tiles(cb_cst, cb_o0, C_P32 + b, n, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_O);
        tile_regs_release();
    }
    cb_push_back(cb_O, 4);
    if (!first) {
        cb_pop_front(cb_O, 4);
    }
    cb_pop_front(cb_o0, 4);
}

// out = rmsnorm(O) * nw * sigmoid(z) -> cb_out (bf16, 4 tiles one-shot)
template <
    uint32_t cb_O,
    uint32_t cb_x,
    uint32_t cb_cst,
    uint32_t cb_sq,
    uint32_t cb_rn,
    uint32_t cb_nw,
    uint32_t cb_tmp,
    uint32_t cb_out,
    uint32_t NB = 0>
ALWI void out_norm(uint32_t eps_bits) {
    cb_wait_front(cb_O, 4);
    cb_wait_front(cb_nw, 4);
    cb_reserve_back(cb_rn, 1);
    cb_reserve_back(cb_sq, 4);
    row_rnorm<NB>(cb_O, 0, cb_cst, cb_sq, 0, cb_rn, 0, 0x3c000000u /* 1/128 */, eps_bits, 0);
    cb_push_back(cb_rn, 1);
    cb_wait_front(cb_rn, 1);
    cb_reserve_back(cb_tmp, 4);
    scale_rows<NB>(cb_O, 0, cb_rn, 0, cb_tmp, 0);
    cb_push_back(cb_tmp, 4);
    cb_wait_front(cb_tmp, 4);
    cb_reserve_back(cb_out, 4);
    if constexpr (NB) {  // two tiles per DST batch: DST 0,1 = tmp * nw, DST 2,3 = sigmoid(z); half the inits
        for (uint32_t t = 0; t < 4; t += 2) {
            tile_regs_acquire();
            cfg_bin(cb_tmp, cb_nw, cb_out);
            mul_bcast_rows_init(cb_tmp, cb_nw);
            mul_tiles_bcast_rows(cb_tmp, cb_nw, t, t, 0);
            mul_tiles_bcast_rows(cb_tmp, cb_nw, t + 1, t + 1, 1);
            cfg_un(cb_x, cb_out);
            copy_init(cb_x);
            copy_tile(cb_x, 12 + t, 2);
            copy_tile(cb_x, 13 + t, 3);
            sigmoid_tile_init();
            sigmoid_tile(2);
            sigmoid_tile(3);
            mul_binary_tile_init();
            mul_binary_tile(0, 2, 0);
            mul_binary_tile(1, 3, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_out, t);
            pack_to(1, cb_out, t + 1);
            tile_regs_release();
        }
        cb_push_back(cb_out, 4);
        return;
    }
    for (uint32_t t = 0; t < 4; t++) {
        tile_regs_acquire();
        cfg_bin(cb_tmp, cb_nw, cb_out);
        mul_bcast_rows_init(cb_tmp, cb_nw);
        mul_tiles_bcast_rows(cb_tmp, cb_nw, t, t, 0);
        cfg_un(cb_x, cb_out);
        copy_init(cb_x);
        copy_tile(cb_x, 12 + t, 1);
        sigmoid_tile_init();
        sigmoid_tile(1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out, t);
        tile_regs_release();
    }
    cb_push_back(cb_out, 4);
}

// Per-user recurrence, v2 (one A.S pass): A = [q_b; k_b] (rows 0, 1), M = dec * A.S (row0 dec q.S, row1 dec k.S = vr),
// U = (V - M) * beta_col (only row 1 = u nonzero), kc = A^T (col0 q, col1 k), Gram = A.kc ([0,1] = q.k),
// S' = dec*S + kc.U (= dec S + k u^T), O += P32_b.M + (P32_b.Gram).U (row b = dec q.S + (q.k) u = q.S').
// CBs: qkv0 8 (A 4, V 4), t1 2, sc 2, S 16 (exact, UnpackToDestFp32), sv 16 (same data, matmul view; NCRISC
// copies it in L1), vr 4 (M), u 4, kc 4, gr 2 (Gram, Gb), sn 16 (written back by BRISC), O FIFO 8.
// cb_t1 slot 0 = exp(gb tile 0): column 0 holds exp(g_b) for every user row b (user_step2 reads its scalar).
// The caller pops cb_t1 after the user loop.
template <uint32_t cb_gb, uint32_t cb_t1>
ALWI void dec_tile() {
    cb_reserve_back(cb_t1, 1);
    cfg_un(cb_gb, cb_t1);
    copy_init(cb_gb);
    tile_regs_acquire();
    copy_tile(cb_gb, 0, 0);
    exp_tile_init();
    exp_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_t1, 0);
    tile_regs_release();
    cb_push_back(cb_t1, 1);
    cb_wait_front(cb_t1, 1);
}

template <
    uint32_t cb_qk,
    uint32_t cb_y,
    uint32_t cb_cst,
    uint32_t cb_gb,
    uint32_t cb_qkv0,
    uint32_t cb_t1,
    uint32_t cb_sc,
    uint32_t cb_S,
    uint32_t cb_sv,
    uint32_t cb_vr,
    uint32_t cb_u,
    uint32_t cb_kc,
    uint32_t cb_gr,
    uint32_t cb_sn,
    uint32_t cb_O>
ALWI void user_step2(uint32_t b, bool first) {
    if (b == 0) {
        Q4_TS(21);
    }
    // 1. A_n = Q32_b.q_n + R32_b.k_n ; V_n = R32_b.v_n
    cb_reserve_back(cb_qkv0, 8);
    cfg_mm(cb_cst, cb_qk, cb_qkv0);
    matmul_init(cb_cst, cb_qk);
    tile_regs_acquire();  // one DST batch per 4 tiles
    for (uint32_t n = 0; n < 4; n++) {
        matmul_tiles(cb_cst, cb_qk, C_Q32 + b, n, n);
        matmul_tiles(cb_cst, cb_qk, C_R32 + b, 4 + n, n);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t n = 0; n < 4; n++) {
        pack_to(n, cb_qkv0, n);
    }
    tile_regs_release();
    cfg_mm(cb_cst, cb_y, cb_qkv0);
    matmul_init(cb_cst, cb_y);
    tile_regs_acquire();
    for (uint32_t n = 0; n < 4; n++) {
        matmul_tiles(cb_cst, cb_y, C_R32 + b, 8 + n, n);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t n = 0; n < 4; n++) {
        pack_to(n, cb_qkv0, 4 + n);
    }
    tile_regs_release();
    cb_push_back(cb_qkv0, 8);
    if (b == 0) {
        Q4_TS(22);
    }
    // 2. dec = exp(g_b): one scalar per user, read from the exp(gb0) tile that dec_tile() computed once per layer
    // into cb_t1 (element [b, 0], fp32 face layout) and applied as an SFPU immediate; sc tile 1 = R32_b.gb1 (beta at
    // [1, 0], the column broadcast of step 5); sc tile 0 unused. Was 2 selection matmuls + E0 matmul + exp + copy.
    const uint32_t dec_bits = read_tile_value(cb_t1, 0, b < 16 ? b * 16 : 512 + (b - 16) * 16);
    cb_reserve_back(cb_sc, 2);
    mm_row(cb_cst, C_R32 + b, cb_gb, 1, 1, cb_sc, 1);
    cb_push_back(cb_sc, 2);
    cb_wait_front(cb_sc, 2);
    cb_wait_front(cb_qkv0, 8);
    if (b == 0) {
        Q4_TS(23);
    }
    // 6 (early). kc = A^T ; Gram = A.kc ; Gb = P32_b.Gram
    cb_reserve_back(cb_kc, 4);
    cfg_un(cb_qkv0, cb_kc);
    transpose_init(cb_qkv0);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) {
        transpose_tile(cb_qkv0, k, k);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t k = 0; k < 4; k++) {
        pack_to(k, cb_kc, k);
    }
    tile_regs_release();
    cb_push_back(cb_kc, 4);
    cb_wait_front(cb_kc, 4);
    cb_reserve_back(cb_gr, 2);
    cfg_mm(cb_qkv0, cb_kc, cb_gr);
    matmul_init(cb_qkv0, cb_kc);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 4; k++) {
        matmul_tiles(cb_qkv0, cb_kc, k, k, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_gr, 0);
    tile_regs_release();
    cb_push_back(cb_gr, 1);
    cb_wait_front(cb_gr, 1);
    cfg_mm(cb_cst, cb_gr, cb_gr);
    matmul_init(cb_cst, cb_gr);
    tile_regs_acquire();
    matmul_tiles(cb_cst, cb_gr, C_P32 + b, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_gr, 0);
    tile_regs_release();
    cb_push_back(cb_gr, 1);
    cb_wait_front(cb_gr, 2);
    if (b == 0) {
        Q4_TS(24);
    }
    // 4. M_n = dec * sum_k A_k . S[k,n]
    // dec is one scalar per user (exp(g) in column 0 of every row of sc tile 0): the unpack thread reads it and hands
    // it to math/pack through the mailbox; scaling by an SFPU immediate replaces a tile copy + broadcast per batch
    cb_wait_front(cb_sv, 16);
    cb_reserve_back(cb_vr, 4);
    {  // all 4 tiles in one DST batch: one matmul init, then the SFPU scale on each
        tile_regs_acquire();
        cfg_mm(cb_qkv0, cb_sv, cb_vr);
        matmul_init(cb_qkv0, cb_sv);
        for (uint32_t n = 0; n < 4; n++) {
            for (uint32_t k = 0; k < 4; k++) {
                matmul_tiles(cb_qkv0, cb_sv, k, k * 4 + n, n);
            }
        }
        binop_with_scalar_tile_init();
        for (uint32_t n = 0; n < 4; n++) {
            mul_unary_tile(n, dec_bits);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < 4; n++) {
            pack_to(n, cb_vr, n);
        }
        tile_regs_release();
    }
    cb_push_back(cb_vr, 4);
    cb_pop_front(cb_sv, 16);
    cb_wait_front(cb_vr, 4);
    if (b == 0) {
        Q4_TS(25);
    }
    // 5. U_n = (V_n - M_n) * beta_col: 2 tiles + the beta tile per DST batch (fewer reconfigs)
    cb_reserve_back(cb_u, 4);
    for (uint32_t n = 0; n < 4; n += 2) {
        tile_regs_acquire();
        cfg_bin(cb_qkv0, cb_vr, cb_u);
        sub_init(cb_qkv0, cb_vr);
        sub_tiles(cb_qkv0, cb_vr, 4 + n, n, 0);
        sub_tiles(cb_qkv0, cb_vr, 5 + n, n + 1, 1);
        cfg_un(cb_sc, cb_u);
        copy_init(cb_sc);
        copy_tile(cb_sc, 1, 2);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(0, 2);
        sfpu_mul_bcast_col(1, 2);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_u, n);
        pack_to(1, cb_u, n + 1);
        tile_regs_release();
    }
    cb_push_back(cb_u, 4);
    cb_wait_front(cb_u, 4);
    if (b == 0) {
        Q4_TS(26);
    }
    // 9. O_n += P32_b.M_n + Gb.U_n
    if (!first) {
        cb_wait_front(cb_O, 4);
    }
    cb_reserve_back(cb_O, 4);
    {  // all 4 output tiles in one DST batch: 3 inits instead of 3 per tile
        tile_regs_acquire();
        if (!first) {
            cfg_un(cb_O, cb_O);
            copy_init(cb_O);
            for (uint32_t n = 0; n < 4; n++) {
                copy_tile(cb_O, n, n);
            }
        }
        cfg_mm(cb_cst, cb_vr, cb_O);
        matmul_init(cb_cst, cb_vr);
        for (uint32_t n = 0; n < 4; n++) {
            matmul_tiles(cb_cst, cb_vr, C_P32 + b, n, n);
        }
        cfg_mm(cb_gr, cb_u, cb_O);
        matmul_init(cb_gr, cb_u);
        for (uint32_t n = 0; n < 4; n++) {
            matmul_tiles(cb_gr, cb_u, 1, n, n);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t n = 0; n < 4; n++) {
            pack_tile(n, cb_O);
        }
        tile_regs_release();
    }
    cb_push_back(cb_O, 4);
    if (!first) {
        cb_pop_front(cb_O, 4);
    }
    cb_pop_front(cb_vr, 4);
    cb_pop_front(cb_gr, 2);
    if (b == 0) {
        Q4_TS(27);
    }
    // 7. S' = dec * S + kc.U   (4 fp32 state tiles per DST batch: dec is an SFPU immediate)
    cb_wait_front(cb_S, 16);
    cb_reserve_back(cb_sn, 16);
    for (uint32_t mi = 0; mi < 4; mi++) {
        const bool st = b == 0 && mi == 1;
        tile_regs_acquire();
        if (st) {
            Q4_TS(30);
        }
        cfg_un(cb_S, cb_sn);
        copy_init(cb_S);
        if (st) {
            Q4_TS(31);
        }
        for (uint32_t j = 0; j < 4; j++) {
            copy_tile(cb_S, mi * 4 + j, j);
        }
        if (st) {
            Q4_TS(32);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 4; j++) {
            mul_unary_tile(j, dec_bits);
        }
        if (st) {
            Q4_TS(33);
            Q4_TS(34);
        }
        cfg_mm(cb_kc, cb_u, cb_sn);
        matmul_init(cb_kc, cb_u);
        if (st) {
            Q4_TS(35);
        }
        for (uint32_t j = 0; j < 4; j++) {
            matmul_tiles(cb_kc, cb_u, mi, j, j);
        }
        if (st) {
            Q4_TS(36);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < 4; j++) {
            pack_to(j, cb_sn, mi * 4 + j);
        }
        tile_regs_release();
        if (st) {
            Q4_TS(37);
        }
    }
    cb_push_back(cb_sn, 16);
    cb_pop_front(cb_S, 16);
    cb_pop_front(cb_kc, 4);
    cb_pop_front(cb_u, 4);
    cb_pop_front(cb_sc, 2);
    cb_pop_front(cb_qkv0, 8);
    if (b == 0) {
        Q4_TS(28);
    }
}

#endif
}  // namespace q4::gdn
