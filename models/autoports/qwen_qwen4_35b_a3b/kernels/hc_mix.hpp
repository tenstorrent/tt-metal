// SPDX-License-Identifier: Apache-2.0
// Hyper-connection mix stage (GatedResidual.mix) for one decode layer, distributed over 64 "HC" cores.
//
//   x [B, 4*2048] (stream-major), xn_s = x_s * rsqrt(mean(x_s^2) + eps) * (1 + w_s)
//   d = xn @ Wd^T  [B, 256 + 4]       (Wd = [input_mix_weight_down; block_inject_weight])
//   h = silu(d[:256] / 4), inj = 2 sigmoid(d[256:260] / 4)
//   g = sigmoid(h @ Wu^T) [B, 8192]; block_in = mean_s(g_s * xn_s) [B, 2048]
//
// HC core j (0..63) owns hidden column tile j of every stream: x tiles {s*64+j}.
// Leaders (j % 8 == 0) sum their group's partials; the hub sums the leaders' and does the vector math.
//
// CBs (one-shot): x(4) cst(N_CONST) nw(4) wd(36) wu(32) sq(4,fp32) ss(1,fp32) ssr(8,fp32) ssl(1,fp32)
//   r(4) xn(4) dp(9,fp32) dpr(72,fp32) dl(9,fp32) h(8) inj(4) g(4) bin(1) hs(16,fp32 hub scratch) tmp(4)
#pragma once
#include "common.hpp"

namespace q4::hc {

constexpr uint32_t NT_D = 9;  // down-proj N tiles (256 + 4 inject, padded to 288)
constexpr uint32_t NT_H = 8;  // 256 / 32

#if defined(TRISC)
// ---------------------------------------------------------------- HC core compute
// sumsq partial: ss = sum_s (x_s^2) @ E_s  (row sums of stream s land in column s)
template <uint32_t cb_x, uint32_t cb_cst, uint32_t cb_sq, uint32_t cb_ss>
ALWI void hc_sumsq() {
    cb_wait_front(cb_x, 4);
    cb_wait_front(cb_cst, 12);
    cb_reserve_back(cb_sq, 4);
    cfg_bin(cb_x, cb_x, cb_sq);
    mul_init(cb_x, cb_x);
    for (uint32_t s = 0; s < 4; s++) {
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, s, s, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_sq, s);
        tile_regs_release();
    }
    cb_push_back(cb_sq, 4);
    cb_wait_front(cb_sq, 4);
    cb_reserve_back(cb_ss, 1);
    cfg_mm(cb_sq, cb_cst, cb_ss);
    matmul_init(cb_sq, cb_cst);
    tile_regs_acquire();
    for (uint32_t s = 0; s < 4; s++) {
        matmul_tiles(cb_sq, cb_cst, s, 0 /*E_0*/ + s, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_ss, 0);
    tile_regs_release();
    cb_push_back(cb_ss, 1);
}

// sum n tiles of cb_in at [i*stride + off] for i<n into one tile of cb_out slot `oslot`
ALWI void sum_tiles(
    uint32_t cb_in,
    uint32_t n,
    uint32_t stride,
    uint32_t off,
    uint32_t cb_out,
    uint32_t oslot,
    uint32_t scale_bits = 0) {
    cfg_un(cb_in, cb_out);
    copy_init(cb_in);
    tile_regs_acquire();
    copy_tile(cb_in, off, 0);
    reconfig_data_format(cb_in, cb_in);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in);
    for (uint32_t i = 1; i < n; i++) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in, i * stride + off, 0);
    }
    if (scale_bits) {
        binop_with_scalar_tile_init();
        mul_unary_tile(0, scale_bits);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_out, oslot);
    tile_regs_release();
}

// xn_s = (x_s * r_s[col0]) * nw_s[row0]
template <uint32_t cb_x, uint32_t cb_r, uint32_t cb_nw, uint32_t cb_tmp, uint32_t cb_xn>
ALWI void hc_normalize() {
    cb_wait_front(cb_r, 4);
    cb_wait_front(cb_nw, 4);
    cb_reserve_back(cb_tmp, 4);
    cfg_bin(cb_x, cb_r, cb_tmp);
    mul_bcast_cols_init(cb_x, cb_r);
    for (uint32_t s = 0; s < 4; s++) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_x, cb_r, s, s, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_tmp, s);
        tile_regs_release();
    }
    cb_push_back(cb_tmp, 4);
    cb_wait_front(cb_tmp, 4);
    cb_reserve_back(cb_xn, 4);
    cfg_bin(cb_tmp, cb_nw, cb_xn);
    mul_bcast_rows_init(cb_tmp, cb_nw);
    for (uint32_t s = 0; s < 4; s++) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_tmp, cb_nw, s, s, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_xn, s);
        tile_regs_release();
    }
    cb_push_back(cb_xn, 4);
    cb_pop_front(cb_tmp, 4);
}

// dp[n] = sum_s xn_s @ wd[s*9+n]
template <uint32_t cb_xn, uint32_t cb_wd, uint32_t cb_dp>
ALWI void hc_down_partial() {
    cb_wait_front(cb_xn, 4);
    cb_wait_front(cb_wd, 4 * NT_D);
    cb_reserve_back(cb_dp, NT_D);
    cfg_mm(cb_xn, cb_wd, cb_dp);
    matmul_init(cb_xn, cb_wd);
    for (uint32_t n = 0; n < NT_D; n++) {
        tile_regs_acquire();
        for (uint32_t s = 0; s < 4; s++) {
            matmul_tiles(cb_xn, cb_wd, s, s * NT_D + n, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_dp, n);
        tile_regs_release();
    }
    cb_push_back(cb_dp, NT_D);
}

// g_s = sigmoid(h @ wu[s*8 .. s*8+7]); bin = 0.25 * sum_s g_s * xn_s
template <uint32_t cb_h, uint32_t cb_wu, uint32_t cb_g, uint32_t cb_xn, uint32_t cb_bin>
ALWI void hc_up_gate() {
    cb_wait_front(cb_h, NT_H);
    cb_wait_front(cb_wu, 4 * NT_H);
    cb_reserve_back(cb_g, 4);
    cfg_mm(cb_h, cb_wu, cb_g);
    for (uint32_t s = 0; s < 4; s++) {
        matmul_init(cb_h, cb_wu);
        tile_regs_acquire();
        for (uint32_t k = 0; k < NT_H; k++) {
            matmul_tiles(cb_h, cb_wu, k, s * NT_H + k, 0);
        }
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_g, s);
        tile_regs_release();
    }
    cb_push_back(cb_g, 4);
    cb_wait_front(cb_g, 4);
    cb_reserve_back(cb_bin, 1);
    cfg_bin(cb_g, cb_xn, cb_bin);
    mul_init(cb_g, cb_xn, true);
    tile_regs_acquire();
    for (uint32_t s = 0; s < 4; s++) {
        mul_tiles(cb_g, cb_xn, s, s, 0);  // acc_to_dest
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3e800000u);  // 0.25f
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_bin, 0);
    tile_regs_release();
    cb_push_back(cb_bin, 1);
}

// Same as hc_up_gate; for B <= 16 the sigmoid runs on the top two faces only (rows 0..15; other rows unused).
template <uint32_t cb_h, uint32_t cb_wu, uint32_t cb_g, uint32_t cb_xn, uint32_t cb_bin>
ALWI void hc_up_gate_b(uint32_t B) {
    cb_wait_front(cb_h, NT_H);
    cb_wait_front(cb_wu, 4 * NT_H);
    cb_reserve_back(cb_g, 4);
    cfg_mm(cb_h, cb_wu, cb_g);
    for (uint32_t s = 0; s < 4; s++) {
        matmul_init(cb_h, cb_wu);
        tile_regs_acquire();
        for (uint32_t k = 0; k < NT_H; k++) {
            matmul_tiles(cb_h, cb_wu, k, s * NT_H + k, 0);
        }
        sigmoid_tile_init();
        if (B <= 16) {
            sigmoid_tile<ckernel::VectorMode::R>(0);
        } else {
            sigmoid_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_g, s);
        tile_regs_release();
    }
    cb_push_back(cb_g, 4);
    cb_wait_front(cb_g, 4);
    cb_reserve_back(cb_bin, 1);
    cfg_bin(cb_g, cb_xn, cb_bin);
    mul_init(cb_g, cb_xn, true);
    tile_regs_acquire();
    for (uint32_t s = 0; s < 4; s++) {
        mul_tiles(cb_g, cb_xn, s, s, 0);  // acc_to_dest
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3e800000u);  // 0.25f
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_bin, 0);
    tile_regs_release();
    cb_push_back(cb_bin, 1);
}

// Parallel down-proj reducer n (one of NT_D cores): d_n = sum of `nin` partial tiles of cb_in (fp32).
// n < NT_H: h_n = silu(d_n / 4) -> cb_out[0] (bf16). n == NT_H: t = 2 sigmoid(d_n / 4); inj_s = t @ P_s -> cb_out[0..3]
// (needs cb_cst = the 12 HC const tiles, and cb_tmp: one scratch tile).
template <uint32_t cb_in, uint32_t cb_cst, uint32_t cb_tmp, uint32_t cb_out>
ALWI void red_down(uint32_t n, uint32_t nin) {
    cb_wait_front(cb_in, nin);
    const bool inj = n == NT_H;
    const uint32_t dst_cb = inj ? cb_tmp : cb_out;
    cb_reserve_back(dst_cb, 1);
    cfg_un(cb_in, dst_cb);
    copy_init(cb_in);
    tile_regs_acquire();
    copy_tile(cb_in, 0, 0);
    reconfig_data_format(cb_in, cb_in);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in);
    for (uint32_t i = 1; i < nin; i++) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in, i, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3e800000u);  // /4
    if (!inj) {
        silu_tile_init();
        silu_tile(0);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x40000000u);  // *2
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, dst_cb, 0);
    tile_regs_release();
    cb_push_back(dst_cb, 1);
    if (inj) {
        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_cst, 12);
        cb_reserve_back(cb_out, 4);
        cfg_mm(cb_tmp, cb_cst, cb_out);
        matmul_init(cb_tmp, cb_cst);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_cst, 0, 4 /*P_0*/ + s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_out, s);
            tile_regs_release();
        }
        cb_push_back(cb_out, 4);
    }
}

// ---------------------------------------------------------------- dp without r (moe_layer dp_raw)
// The down partial of HC core j covers 4 column tiles of ONE stream s = j / 16 (x tiles s*64 + 4*(j%16) + i), so
// dp_j = r_s * ((x_s * nw_s) @ wd_j) and r factors out: the core sends the raw partial before r is known and the
// reducers apply r_s per stream group (red_down_r).
// sums of squares of 4 tiles of stream s: ss = sum_i x_i^2 @ E_s (row sums land in column s)
template <uint32_t cb_x, uint32_t cb_cst, uint32_t cb_sq, uint32_t cb_ss>
ALWI void hc_sumsq_s(uint32_t s) {
    cb_wait_front(cb_x, 4);
    cb_wait_front(cb_cst, 12);
    cb_reserve_back(cb_sq, 4);
    cfg_bin(cb_x, cb_x, cb_sq);
    mul_init(cb_x, cb_x);
    for (uint32_t i = 0; i < 4; i++) {
        tile_regs_acquire();
        mul_tiles(cb_x, cb_x, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_sq, i);
        tile_regs_release();
    }
    cb_push_back(cb_sq, 4);
    cb_wait_front(cb_sq, 4);
    cb_reserve_back(cb_ss, 1);
    cfg_mm(cb_sq, cb_cst, cb_ss);
    matmul_init(cb_sq, cb_cst);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) {
        matmul_tiles(cb_sq, cb_cst, i, 0 /*E_0*/ + s, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_ss, 0);
    tile_regs_release();
    cb_push_back(cb_ss, 1);
}

// t_i = x_i * nw_i[row0] (no r)
template <uint32_t cb_x, uint32_t cb_nw, uint32_t cb_out>
ALWI void hc_xnw() {
    cb_wait_front(cb_x, 4);
    cb_wait_front(cb_nw, 4);
    cb_reserve_back(cb_out, 4);
    cfg_bin(cb_x, cb_nw, cb_out);
    mul_bcast_rows_init(cb_x, cb_nw);
    for (uint32_t i = 0; i < 4; i++) {
        tile_regs_acquire();
        mul_tiles_bcast_rows(cb_x, cb_nw, i, i, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_out, i);
        tile_regs_release();
    }
    cb_push_back(cb_out, 4);
}

// red_down with r applied: d_n = sum_s r_s[col 0] * (sum of slots 16s .. 16s+15 of cb_in), r_s from cb_r (bf16,
// exact in DEST; the multiply and the stream adds are fp32 SFPU ops). Then as red_down.
template <uint32_t cb_in, uint32_t cb_cst, uint32_t cb_tmp, uint32_t cb_out, uint32_t cb_r>
ALWI void red_down_r(uint32_t n) {
    cb_wait_front(cb_in, 64);
    const bool inj = n == NT_H;
    const uint32_t dst_cb = inj ? cb_tmp : cb_out;
    cb_reserve_back(dst_cb, 1);
    tile_regs_acquire();
    for (uint32_t s = 0; s < 4; s++) {
        const uint32_t k = s == 0 ? 0 : 1;  // DEST 0: total, 1: stream sum, 2: r_s
        cfg_un(cb_in, dst_cb);
        copy_init(cb_in);
        copy_tile(cb_in, 16 * s, k);
        reconfig_data_format(cb_in, cb_in);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in);
        for (uint32_t i = 1; i < 16; i++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_in, 16 * s + i, k);
        }
        if (s == 0) {
            cb_wait_front(cb_r, 4);
        }
        cfg_un(cb_r, dst_cb);
        copy_init(cb_r);
        copy_tile(cb_r, s, 2);
        sfpu_mul_bcast_col_init();
        sfpu_mul_bcast_col(k, 2);
        if (s > 0) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3e800000u);  // /4
    if (!inj) {
        silu_tile_init();
        silu_tile(0);
    } else {
        sigmoid_tile_init();
        sigmoid_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x40000000u);  // *2
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, dst_cb, 0);
    tile_regs_release();
    cb_push_back(dst_cb, 1);
    if (inj) {
        cb_wait_front(cb_tmp, 1);
        cb_wait_front(cb_cst, 12);
        cb_reserve_back(cb_out, 4);
        cfg_mm(cb_tmp, cb_cst, cb_out);
        matmul_init(cb_tmp, cb_cst);
        for (uint32_t s = 0; s < 4; s++) {
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_cst, 0, 4 /*P_0*/ + s, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_to(0, cb_out, s);
            tile_regs_release();
        }
        cb_push_back(cb_out, 4);
    }
}

// ---------------------------------------------------------------- hub compute
// R = rsqrt(sum/2048 + eps) [cols 0..3]; r_s = R @ P_s -> cb_r[s]
template <uint32_t cb_ssr, uint32_t cb_hs, uint32_t cb_cst, uint32_t cb_r>
ALWI void hub_norm(uint32_t eps_bits) {
    cb_wait_front(cb_ssr, 8);
    cb_reserve_back(cb_hs, 1);
    cfg_un(cb_ssr, cb_hs);
    copy_init(cb_ssr);
    tile_regs_acquire();
    copy_tile(cb_ssr, 0, 0);
    reconfig_data_format(cb_ssr, cb_ssr);
    add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_ssr);
    for (uint32_t i = 1; i < 8; i++) {
        add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_ssr, i, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, 0x3a000000u);  // 1/2048
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_to(0, cb_hs, 0);
    tile_regs_release();
    cb_push_back(cb_hs, 1);
    cb_wait_front(cb_hs, 1);
    cb_reserve_back(cb_r, 4);
    cfg_mm(cb_hs, cb_cst, cb_r);
    matmul_init(cb_hs, cb_cst);
    for (uint32_t s = 0; s < 4; s++) {
        tile_regs_acquire();
        matmul_tiles(cb_hs, cb_cst, 0, 4 /*P_0*/ + s, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_r, s);
        tile_regs_release();
    }
    cb_push_back(cb_r, 4);
}

// d = sum of 8 leader partials; h = silu(d/4) (8 tiles); inj_s = (2 sigmoid(d[8]/4)) @ P_s
template <uint32_t cb_dpr, uint32_t cb_hs, uint32_t cb_cst, uint32_t cb_h, uint32_t cb_inj>
ALWI void hub_down() {
    cb_wait_front(cb_dpr, 8 * NT_D);
    cb_reserve_back(cb_h, NT_H);
    cb_reserve_back(cb_hs, 1);  // slot 1 of hub scratch: inject tile
    for (uint32_t n = 0; n < NT_D; n++) {
        const uint32_t out_cb = (n < NT_H) ? cb_h : cb_hs;
        cfg_un(cb_dpr, out_cb);
        copy_init(cb_dpr);
        tile_regs_acquire();
        copy_tile(cb_dpr, n, 0);
        reconfig_data_format(cb_dpr, cb_dpr);
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_dpr);
        for (uint32_t g = 1; g < 8; g++) {
            add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(cb_dpr, g * NT_D + n, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, 0x3e800000u);  // /4
        if (n < NT_H) {
            silu_tile_init();
            silu_tile(0);
        } else {
            sigmoid_tile_init();
            sigmoid_tile(0);
            binop_with_scalar_tile_init();
            mul_unary_tile(0, 0x40000000u);  // *2
        }
        tile_regs_commit();
        tile_regs_wait();
        if (n < NT_H) {
            pack_to(0, cb_h, n);
        } else {
            pack_to(0, cb_hs, 0);
        }
        tile_regs_release();
    }
    cb_push_back(cb_h, NT_H);
    cb_push_back(cb_hs, 1);
    cb_wait_front(cb_hs, 2);
    cb_reserve_back(cb_inj, 4);
    cfg_mm(cb_hs, cb_cst, cb_inj);
    matmul_init(cb_hs, cb_cst);
    for (uint32_t s = 0; s < 4; s++) {
        tile_regs_acquire();
        matmul_tiles(cb_hs, cb_cst, 1, 4 /*P_0*/ + s, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_to(0, cb_inj, s);
        tile_regs_release();
    }
    cb_push_back(cb_inj, 4);
}
#endif

}  // namespace q4::hc
