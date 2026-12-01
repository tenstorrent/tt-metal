// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// phase 1   each of this core's columns: x (1x32 tiles) @ w column (32x32 tiles) -> one 1x32 tile.
// phase 2   q:  s_q = rsqrt(sum(q_a^2) / q_lora + eps); each of this core's q tiles = s_q * (q_a @ w_q_b column),
//               RoPE on a head's trailing rope tiles.
//           kv: s_kv over the latent; a latent tile = s_kv * (c * gamma), a rope tile = RoPE(k_rope).
// Phase-2 tiles are 32x32 with the data in row 0 (the reader's layout): every product, sum and RoPE below keeps row
// 0's result a function of row 0 alone, so the other rows (whatever they hold) never reach the outputs. Every switch
// between the 1x32 and 32x32 tiles, or between CB formats, reconfigures the packer's tile dims too
// (pack_reconfig_data_format<true>): a format-only reconfig keeps the previous tile's face layout.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {
constexpr uint32_t CB_X = 0, CB_W1 = 1, CB_P1_OUT = 2, CB_QA = 4, CB_WQB = 5, CB_SCALE_Q = 6, CB_MM = 7, CB_TMP = 8,
                   CB_ROT = 9, CB_A = 10, CB_B = 11, CB_CS = 12, CB_TRANS = 13, CB_Q_OUT = 14, CB_KV = 15,
                   CB_GAMMA = 16, CB_SCALE_KV = 17, CB_KV_OUT = 18;

// scale_cb[0][0] = rsqrt(sum over tiles [0, count) of src's row 0 squared * inv_n + eps), as matmul(src, src^T)
// accumulated: (src @ src^T)[0][0] is row 0's dot product with itself.
template <uint32_t count>
ALWI void rms_scale(uint32_t src, uint32_t scale_cb, uint32_t inv_n_bits, uint32_t eps_bits) {
    CircularBuffer out(scale_cb);
    reconfig_full_operand(src, src);
    pack_reconfig_data_format<true>(scale_cb);
    matmul_init(src, src, /*transpose=*/1);
    out.reserve_back(1);
    tile_regs_acquire();
    for (uint32_t t = 0; t < count; ++t) {
        matmul_tiles(src, src, t, t, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, inv_n_bits);
    add_unary_tile(0, eps_bits);
    rsqrt_tile_init();
    rsqrt_tile(0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, scale_cb);
    tile_regs_release();
    out.push_back(1);
}

// out_cb += src[idx] * scale_cb[0][0].
ALWI void scale_tile(uint32_t src, uint32_t idx, uint32_t scale_cb, uint32_t out_cb) {
    CircularBuffer out(out_cb);
    reconfig_full_operand(src, scale_cb);
    pack_reconfig_data_format<true>(out_cb);
    mul_bcast_scalar_init(src, scale_cb);
    out.reserve_back(1);
    tile_regs_acquire();
    mul_tiles_bcast_scalar(src, scale_cb, idx, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    out.push_back(1);
}

// out_cb += op(a[ia], b[ib]) for an elementwise mul / add.
template <bool is_mul>
ALWI void binary_tile(uint32_t a, uint32_t ia, uint32_t b, uint32_t ib, uint32_t out_cb) {
    CircularBuffer out(out_cb);
    reconfig_full_operand(a, b);
    pack_reconfig_data_format<true>(out_cb);
    if constexpr (is_mul) {
        mul_init(a, b);
    } else {
        add_init(a, b);
    }
    out.reserve_back(1);
    tile_regs_acquire();
    if constexpr (is_mul) {
        mul_tiles(a, b, ia, ib, 0);
    } else {
        add_tiles(a, b, ia, ib, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    out.push_back(1);
}

// out_cb += src[idx] * cos_r + (src[idx] @ trans_mat) * sin_r: the interleaved pairs of the tile rotated in place.
template <uint32_t rope_t>
ALWI void rope_tile(uint32_t src, uint32_t idx, uint32_t r, uint32_t out_cb) {
    CircularBuffer rot(CB_ROT), ca(CB_A), cb(CB_B);
    // rot = src @ trans_mat
    reconfig_full_operand(CB_TRANS, src);
    pack_reconfig_data_format<true>(CB_ROT);
    matmul_init(src, CB_TRANS, /*transpose=*/0);
    rot.reserve_back(1);
    tile_regs_acquire();
    matmul_tiles(src, CB_TRANS, idx, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, CB_ROT);
    tile_regs_release();
    rot.push_back(1);

    binary_tile<true>(src, idx, CB_CS, r, CB_A);
    rot.wait_front(1);
    binary_tile<true>(CB_ROT, 0, CB_CS, rope_t + r, CB_B);
    rot.pop_front(1);
    ca.wait_front(1);
    cb.wait_front(1);
    binary_tile<false>(CB_A, 0, CB_B, 0, out_cb);
    ca.pop_front(1);
    cb.pop_front(1);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t k_tiles = get_named_compile_time_arg_val("k_tiles");
    constexpr uint32_t q_lora_t = get_named_compile_time_arg_val("q_lora_t");
    constexpr uint32_t kv_lora_t = get_named_compile_time_arg_val("kv_lora_t");
    constexpr uint32_t rope_t = get_named_compile_time_arg_val("rope_t");
    constexpr uint32_t kv_t = get_named_compile_time_arg_val("kv_t");
    constexpr uint32_t head_t = get_named_compile_time_arg_val("head_t");
    constexpr uint32_t t_q = get_named_compile_time_arg_val("t_q");
    constexpr uint32_t max_p1 = get_named_compile_time_arg_val("max_p1");
    constexpr uint32_t max_kv = get_named_compile_time_arg_val("max_kv");
    constexpr uint32_t inv_q_bits = get_named_compile_time_arg_val("inv_q_bits");
    constexpr uint32_t inv_kv_bits = get_named_compile_time_arg_val("inv_kv_bits");
    constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");

    uint32_t arg = 0;
    const uint32_t num_p1 = get_arg_val<uint32_t>(arg++);
    arg += max_p1;
    const uint32_t num_q = get_arg_val<uint32_t>(arg++);
    const uint32_t q_first = get_arg_val<uint32_t>(arg++);
    const uint32_t num_kv = get_arg_val<uint32_t>(arg++);
    uint32_t kv[max_kv];
    for (uint32_t s = 0; s < max_kv; ++s) {
        kv[s] = get_arg_val<uint32_t>(arg++);
    }

    CircularBuffer cb_x(CB_X), cb_w1(CB_W1), cb_p1(CB_P1_OUT), cb_qa(CB_QA), cb_wqb(CB_WQB), cb_sq(CB_SCALE_Q),
        cb_mm(CB_MM), cb_tmp(CB_TMP), cb_cs(CB_CS), cb_trans(CB_TRANS), cb_kv(CB_KV), cb_gamma(CB_GAMMA),
        cb_skv(CB_SCALE_KV);

    compute_kernel_hw_startup(CB_X, CB_W1, CB_P1_OUT);

    // ---- phase 1 ----
    if (num_p1 > 0) {
        cb_x.wait_front(k_tiles);
        for (uint32_t s = 0; s < num_p1; ++s) {
            cb_w1.wait_front(k_tiles);
            reconfig_full_operand(CB_W1, CB_X);
            pack_reconfig_data_format<true>(CB_P1_OUT);
            matmul_init(CB_X, CB_W1, /*transpose=*/0);
            cb_p1.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = 0; k < k_tiles; ++k) {
                matmul_tiles(CB_X, CB_W1, k, k, 0);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, CB_P1_OUT);
            tile_regs_release();
            cb_p1.push_back(1);
            cb_w1.pop_front(k_tiles);
        }
        cb_x.pop_front(k_tiles);
    }

    if (num_q == 0 && num_kv == 0) {
        return;
    }
    cb_cs.wait_front(2 * rope_t);
    cb_trans.wait_front(1);

    // ---- phase 2: q ----
    if (num_q > 0) {
        cb_qa.wait_front(q_lora_t);
        rms_scale<q_lora_t>(CB_QA, CB_SCALE_Q, inv_q_bits, eps_bits);

        cb_wqb.wait_front(q_lora_t * t_q);
        reconfig_full_operand(CB_WQB, CB_QA);
        pack_reconfig_data_format<true>(CB_MM);
        matmul_init(CB_QA, CB_WQB, /*transpose=*/0);
        cb_mm.reserve_back(num_q);
        tile_regs_acquire();
        for (uint32_t k = 0; k < q_lora_t; ++k) {
            for (uint32_t j = 0; j < num_q; ++j) {
                matmul_tiles(CB_QA, CB_WQB, k, k * t_q + j, j);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < num_q; ++j) {
            pack_tile(j, CB_MM);
        }
        tile_regs_release();
        cb_mm.push_back(num_q);

        cb_sq.wait_front(1);
        cb_mm.wait_front(num_q);
        for (uint32_t j = 0; j < num_q; ++j) {
            const uint32_t in_head = (q_first + j) % head_t;
            if (in_head + rope_t >= head_t) {
                scale_tile(CB_MM, j, CB_SCALE_Q, CB_TMP);
                cb_tmp.wait_front(1);
                rope_tile<rope_t>(CB_TMP, 0, in_head + rope_t - head_t, CB_Q_OUT);
                cb_tmp.pop_front(1);
            } else {
                scale_tile(CB_MM, j, CB_SCALE_Q, CB_Q_OUT);
            }
        }
        cb_mm.pop_front(num_q);
        cb_sq.pop_front(1);
        cb_wqb.pop_front(q_lora_t * t_q);
        cb_qa.pop_front(q_lora_t);
    }

    // ---- phase 2: kv ----
    if (num_kv > 0) {
        cb_kv.wait_front(kv_t);
        uint32_t num_latent = 0;
        for (uint32_t s = 0; s < num_kv; ++s) {
            num_latent += kv[s] < kv_lora_t ? 1u : 0u;
        }
        if (num_latent > 0) {
            rms_scale<kv_lora_t>(CB_KV, CB_SCALE_KV, inv_kv_bits, eps_bits);
            cb_skv.wait_front(1);
            cb_gamma.wait_front(num_latent);
        }
        uint32_t g = 0;
        for (uint32_t s = 0; s < num_kv; ++s) {
            const uint32_t v = kv[s];
            if (v < kv_lora_t) {
                binary_tile<true>(CB_KV, v, CB_GAMMA, g++, CB_TMP);
                cb_tmp.wait_front(1);
                scale_tile(CB_TMP, 0, CB_SCALE_KV, CB_KV_OUT);
                cb_tmp.pop_front(1);
            } else {
                rope_tile<rope_t>(CB_KV, v, v - kv_lora_t, CB_KV_OUT);
            }
        }
        if (num_latent > 0) {
            cb_gamma.pop_front(num_latent);
            cb_skv.pop_front(1);
        }
        cb_kv.pop_front(kv_t);
    }

    cb_cs.pop_front(2 * rope_t);
    cb_trans.pop_front(1);
}
