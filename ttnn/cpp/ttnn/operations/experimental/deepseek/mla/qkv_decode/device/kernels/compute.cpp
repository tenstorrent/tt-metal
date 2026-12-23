// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// phase 1   each of this core's columns: x (1x32 tiles) @ w column (32x32 tiles) -> one 1x32 tile.
// phase 2   q:  s_q = rsqrt(sum(q_a^2) / q_lora + eps); each of this core's q tiles = s_q * (q_a @ w_q_b column),
//               RoPE on a head's trailing rope tiles.
//           kv: s_kv over the latent; a latent tile = s_kv * (c * gamma), a rope tile = RoPE(k_rope).
//           indexer query tiles (after q's): as q's, RoPE on each head's leading rope tiles.
//           indexer key: mean = row 0 of (sum_t k_t @ ONES) / d, kc = k - mean, rstd = rsqrt(kc . kc / d + eps),
//               a tile = (kc * rstd) * weight + bias, RoPE'd when it is one of the leading rope tiles.
// phase 3   absorb: each of this core's q_lat tiles = q_nope_h @ (head h's W_uk column), q_nope_h gathered on-chip.
// Phase-2 tiles are 32x32 with the data in row 0 (the reader's layout): every product, sum and RoPE below keeps row
// 0's result a function of row 0 alone, so the other rows (whatever they hold) never reach the outputs. Every switch
// between the 1x32 and 32x32 tiles, or between CB formats, reconfigures the packer's tile dims too
// (pack_reconfig_data_format<true>): a format-only reconfig keeps the previous tile's face layout.
// tokens T > 1: rows 0..T-1 are the tokens (the reader zeroes the rest) and each norm's scale is per row: diag(G) of
// G = sum_t x_t @ x_t^T, spread along each row as (G * I) @ ONES, then scaled elementwise.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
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
                   CB_ROT = 9, CB_A = 10, CB_PART = 11, CB_CS = 12, CB_TRANS = 13, CB_Q_OUT = 14, CB_KV = 15,
                   CB_GAMMA = 16, CB_SCALE_KV = 17, CB_KV_OUT = 18, CB_IK = 20, CB_IKN = 21, CB_ONES = 22, CB_MEAN = 23,
                   CB_KC = 24, CB_SCALE_IK = 25, CB_IK_OUT = 26, CB_QN = 28, CB_WUK = 29, CB_A_OUT = 30, CB_IDENT = 31;

// out_cb += op(a[ia], b[ib]) for an elementwise mul / add / sub.
enum class Bin { Mul, Add, Sub };
template <Bin op>
ALWI void binary_tile(uint32_t a, uint32_t ia, uint32_t b, uint32_t ib, uint32_t out_cb) {
    CircularBuffer out(out_cb);
    reconfig_full_operand(a, b);
    pack_reconfig_data_format<true>(out_cb);
    if constexpr (op == Bin::Mul) {
        mul_init(a, b);
    } else if constexpr (op == Bin::Add) {
        add_init(a, b);
    } else {
        sub_init(a, b);
    }
    out.reserve_back(1);
    tile_regs_acquire();
    if constexpr (op == Bin::Mul) {
        mul_tiles(a, b, ia, ib, 0);
    } else if constexpr (op == Bin::Add) {
        add_tiles(a, b, ia, ib, 0);
    } else {
        sub_tiles(a, b, ia, ib, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    out.push_back(1);
}

// out_cb += src[idx] * scale_cb[0][0] (tokens > 1: * scale_cb elementwise, the per-row scales).
template <uint32_t tokens>
ALWI void scale_tile(uint32_t src, uint32_t idx, uint32_t scale_cb, uint32_t out_cb) {
    if constexpr (tokens > 1) {
        binary_tile<Bin::Mul>(src, idx, scale_cb, 0, out_cb);
        return;
    }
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

// tokens == 1: scale_cb[0][0] = rsqrt(sum over tiles [0, count) of src's row 0 squared * inv_n + eps), as
// matmul(src, src^T) accumulated: (src @ src^T)[0][0] is row 0's dot product with itself.
// tokens > 1: every column of scale_cb's row r = rsqrt(row r's sum of squares * inv_n + eps): R = rsqrt(|G| * inv_n +
// eps) of G = sum src @ src^T on the whole tile in DEST (as tokens == 1 does on [0][0]; |G| keeps the cross-token
// entries finite), into CB_TMP; R * I (CB_ROT); then @ ONES spreads each diagonal entry along its row. Every step
// after DEST is exact on R's TF32 value, the operand the tokens == 1 scaling multiplies by too.
// for_tiles(add) calls add(t) for every t in [0, count), in any order (it may wait for the tiles as they land).
template <uint32_t tokens, typename ForTiles>
ALWI void rms_scale_over(
    uint32_t src, uint32_t scale_cb, uint32_t inv_n_bits, uint32_t eps_bits, const ForTiles& for_tiles) {
    CircularBuffer out(scale_cb);
    reconfig_full_operand(src, src);
    pack_reconfig_data_format<true>(tokens > 1 ? CB_TMP : scale_cb);
    matmul_init(src, src, /*transpose=*/1);
    if constexpr (tokens > 1) {
        CircularBuffer gram(CB_TMP), diag(CB_ROT);
        gram.reserve_back(1);
        tile_regs_acquire();
        for_tiles([&](uint32_t t) { matmul_tiles(src, src, t, t, 0); });
        abs_tile_init();
        abs_tile(0);
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_n_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, CB_TMP);
        tile_regs_release();
        gram.push_back(1);
        gram.wait_front(1);
        // R as the srcB operand here and below (matmul in0, the scaling's b), as tokens == 1's bcast-scalar
        // multiply takes it: its fp32 -> TF32 conversion then matches
        binary_tile<Bin::Mul>(CB_IDENT, 0, CB_TMP, 0, CB_ROT);
        gram.pop_front(1);
        diag.wait_front(1);
        reconfig_full_operand(CB_ONES, CB_ROT);
        pack_reconfig_data_format<true>(scale_cb);
        matmul_init(CB_ROT, CB_ONES, /*transpose=*/0);
        out.reserve_back(1);
        tile_regs_acquire();
        matmul_tiles(CB_ROT, CB_ONES, 0, 0, 0);
        diag.pop_front(1);
    } else {
        out.reserve_back(1);
        tile_regs_acquire();
        for_tiles([&](uint32_t t) { matmul_tiles(src, src, t, t, 0); });
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_n_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, scale_cb);
    tile_regs_release();
    out.push_back(1);
}

template <uint32_t count, uint32_t tokens>
ALWI void rms_scale(uint32_t src, uint32_t scale_cb, uint32_t inv_n_bits, uint32_t eps_bits) {
    rms_scale_over<tokens>(src, scale_cb, inv_n_bits, eps_bits, [](const auto& add) {
        for (uint32_t t = 0; t < count; ++t) {
            add(t);
        }
    });
}

// out_cb += src[idx] * cos_r + (src[idx] @ trans_mat) * sin_r: the interleaved pairs of the tile rotated in place.
template <uint32_t rope_t>
ALWI void rope_tile(uint32_t src, uint32_t idx, uint32_t r, uint32_t out_cb) {
    CircularBuffer rot(CB_ROT), ca(CB_A);  // CB_A: [src * cos, rot * sin]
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

    binary_tile<Bin::Mul>(src, idx, CB_CS, r, CB_A);
    rot.wait_front(1);
    binary_tile<Bin::Mul>(CB_ROT, 0, CB_CS, rope_t + r, CB_A);
    rot.pop_front(1);
    ca.wait_front(2);
    binary_tile<Bin::Add>(CB_A, 0, CB_A, 1, out_cb);
    ca.pop_front(2);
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
    constexpr uint32_t wuk_local = get_named_compile_time_arg_val("wuk_local");
    constexpr uint32_t wqb_chunks = get_named_compile_time_arg_val("wqb_chunks");
    constexpr uint32_t wqb_kc = q_lora_t / wqb_chunks;
    constexpr uint32_t max_p1 = get_named_compile_time_arg_val("max_p1");
    constexpr uint32_t max_kv = get_named_compile_time_arg_val("max_kv");
    constexpr uint32_t inv_q_bits = get_named_compile_time_arg_val("inv_q_bits");
    constexpr uint32_t inv_kv_bits = get_named_compile_time_arg_val("inv_kv_bits");
    constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps_bits");
    constexpr uint32_t q_tiles = get_named_compile_time_arg_val("q_tiles");
    // 1 without an indexer query (never used then; keeps the modulo below defined)
    constexpr uint32_t idx_head_t =
        get_named_compile_time_arg_val("idx_head_t") > 0 ? get_named_compile_time_arg_val("idx_head_t") : 1;
    constexpr uint32_t ik_t = get_named_compile_time_arg_val("ik_t");
    constexpr uint32_t max_ik = get_named_compile_time_arg_val("max_ik");
    constexpr uint32_t inv_ik_bits = get_named_compile_time_arg_val("inv_ik_bits");
    constexpr uint32_t ik_eps_bits = get_named_compile_time_arg_val("ik_eps_bits");
    constexpr uint32_t absorb = get_named_compile_time_arg_val("absorb");
    constexpr uint32_t t_a = get_named_compile_time_arg_val("t_a");
    constexpr uint32_t nope_t = get_named_compile_time_arg_val("nope_t");
    constexpr uint32_t ks = get_named_compile_time_arg_val("ks");  // phase-1 K split (1: whole columns)
    constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
    // q_a arrives a chip's run at a time (chip + 1, chip + 2, ... mod ring; this chip's last): the matmul adds each as
    // it lands, the norm's scale (a per-token scalar: w_q_b carries q_a_norm's weight) applies after
    constexpr uint32_t qa_stream = get_named_compile_time_arg_val("qa_stream");
    constexpr uint32_t per_t = get_named_compile_time_arg_val("per_t");
    constexpr uint32_t ring = get_named_compile_time_arg_val("idx_ring_size");
    constexpr uint32_t n_cores = get_named_compile_time_arg_val("n_cores");
    constexpr uint32_t norm_core = get_named_compile_time_arg_val("norm_core");  // n_cores: none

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
    const uint32_t num_ik = get_arg_val<uint32_t>(arg++);
    uint32_t ik[max_ik];
    for (uint32_t s = 0; s < max_ik; ++s) {
        ik[s] = get_arg_val<uint32_t>(arg++);
    }
    const uint32_t num_a = get_arg_val<uint32_t>(arg++);
    arg += 1;  // a_first
    const bool is_norm = get_arg_val<uint32_t>(arg++) == norm_core;
    const uint32_t k0 = get_arg_val<uint32_t>(arg++);
    const uint32_t k1 = get_arg_val<uint32_t>(arg++);
    const uint32_t part = get_arg_val<uint32_t>(arg++);  // > 0: K piece `part` of a column, summed by its owner
    arg += 2;                                            // the owner's NoC x / y
    const uint32_t chip = get_arg_val<uint32_t>(arg++);  // this chip's place on the line

    CircularBuffer cb_x(CB_X), cb_w1(CB_W1), cb_p1(CB_P1_OUT), cb_qa(CB_QA), cb_wqb(CB_WQB), cb_sq(CB_SCALE_Q),
        cb_mm(CB_MM), cb_tmp(CB_TMP), cb_cs(CB_CS), cb_trans(CB_TRANS), cb_kv(CB_KV), cb_gamma(CB_GAMMA),
        cb_skv(CB_SCALE_KV);

    compute_kernel_hw_startup(CB_X, CB_W1, CB_P1_OUT);

    // ---- phase 1 ----
    if (num_p1 > 0) {
        cb_x.wait_front(k_tiles);
        // this core's K range [k0, k1) of each column; a K-split column's owner adds the other pieces (fp32 1x32,
        // through the identity) before packing, a piece goes out in fp32
        const uint32_t out_cb = part > 0 ? CB_PART : CB_P1_OUT;
        CircularBuffer cb_out(out_cb);
        for (uint32_t s = 0; s < num_p1; ++s) {
            cb_w1.wait_front(k1 - k0);
            reconfig_full_operand(CB_W1, CB_X);
            pack_reconfig_data_format<true>(out_cb);
            matmul_init(CB_X, CB_W1, /*transpose=*/0);
            cb_out.reserve_back(1);
            tile_regs_acquire();
            for (uint32_t k = k0; k < k1; ++k) {
                matmul_tiles(CB_X, CB_W1, k, k - k0, 0);
            }
            if constexpr (ks > 1) {
                if (part == 0) {
                    CircularBuffer cb_part(CB_PART), cb_ident(CB_IDENT);
                    cb_part.wait_front(ks - 1);
                    cb_ident.wait_front(1);
                    reconfig_full_operand(CB_IDENT, CB_PART);
                    matmul_init(CB_PART, CB_IDENT, /*transpose=*/0);
                    for (uint32_t i = 0; i + 1 < ks; ++i) {
                        matmul_tiles(CB_PART, CB_IDENT, i, 0, 0);
                    }
                    cb_part.pop_front(ks - 1);
                    if constexpr (tokens == 1) {  // tokens > 1: phase 2's norms use it too
                        cb_ident.pop_front(1);
                    }
                }
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, out_cb);
            tile_regs_release();
            cb_out.push_back(1);
            cb_w1.pop_front(k1 - k0);
        }
        cb_x.pop_front(k_tiles);
    }

    if (num_q > 0 || num_kv > 0 || num_ik > 0 || is_norm) {
        cb_cs.wait_front(2 * rope_t);
        cb_trans.wait_front(1);
        if constexpr (tokens > 1) {  // the per-row norms' identity and ones tiles, kept to the end of phase 2
            CircularBuffer(CB_IDENT).wait_front(1);
            CircularBuffer(CB_ONES).wait_front(1);
        }

        // ---- phase 2: q ----
        // f(k) for every q_a tile k (at its place in CB_QA), a chip's run at a time as the runs land
        const auto for_landed_qa = [&](const auto& f) {
            uint32_t have = 0;
            for (uint32_t m = 0; m < ring; ++m) {
                const uint32_t lo = ((chip + 1 + m) % ring) * per_t;
                const uint32_t hi = lo + per_t < q_lora_t ? lo + per_t : q_lora_t;
                if (lo >= hi) {
                    continue;
                }
                have += hi - lo;
                cb_qa.wait_front(have);
                for (uint32_t k = lo; k < hi; ++k) {
                    f(k);
                }
            }
        };
        if constexpr (norm_core < n_cores) {
            if (is_norm) {  // no q tiles here: q_a's scale for the cores that have them (the writer multicasts it)
                rms_scale_over<tokens>(CB_QA, CB_SCALE_Q, inv_q_bits, eps_bits, for_landed_qa);
                cb_qa.pop_front(q_lora_t);
            }
        }
        if (num_q > 0 && qa_stream) {
            cb_wqb.wait_front(q_lora_t * t_q);
            reconfig_full_operand(CB_WQB, CB_QA);
            pack_reconfig_data_format<true>(CB_MM);
            matmul_init(CB_QA, CB_WQB, /*transpose=*/0);
            cb_mm.reserve_back(num_q);
            tile_regs_acquire();
            for_landed_qa([&](uint32_t k) {
                for (uint32_t j = 0; j < num_q; ++j) {
                    matmul_tiles(CB_QA, CB_WQB, k, k * t_q + j, j);
                }
            });
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < num_q; ++j) {
                pack_tile(j, CB_MM);
            }
            tile_regs_release();
            cb_mm.push_back(num_q);
            cb_wqb.pop_front(q_lora_t * t_q);
            if constexpr (norm_core == n_cores) {
                rms_scale<q_lora_t, tokens>(CB_QA, CB_SCALE_Q, inv_q_bits, eps_bits);
            }
        } else if (num_q > 0) {
            cb_qa.wait_front(q_lora_t);
            rms_scale<q_lora_t, tokens>(CB_QA, CB_SCALE_Q, inv_q_bits, eps_bits);

            cb_wqb.wait_front(wqb_kc * t_q);
            reconfig_full_operand(CB_WQB, CB_QA);
            pack_reconfig_data_format<true>(CB_MM);
            matmul_init(CB_QA, CB_WQB, /*transpose=*/0);
            cb_mm.reserve_back(num_q);
            tile_regs_acquire();
            for (uint32_t c = 0; c < wqb_chunks; ++c) {
                if (c > 0) {
                    cb_wqb.wait_front(wqb_kc * t_q);
                }
                for (uint32_t kk = 0; kk < wqb_kc; ++kk) {
                    for (uint32_t j = 0; j < num_q; ++j) {
                        matmul_tiles(CB_QA, CB_WQB, c * wqb_kc + kk, kk * t_q + j, j);
                    }
                }
                cb_wqb.pop_front(wqb_kc * t_q);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < num_q; ++j) {
                pack_tile(j, CB_MM);
            }
            tile_regs_release();
            cb_mm.push_back(num_q);
        }
        if (num_q > 0) {
            cb_sq.wait_front(1);
            cb_mm.wait_front(num_q);
            for (uint32_t j = 0; j < num_q; ++j) {
                const uint32_t g = q_first + j;
                // q: RoPE on each head's trailing rope tiles; the indexer query: on each head's leading ones
                bool rope = false;
                uint32_t r = 0;
                if (g < q_tiles) {
                    const uint32_t in_head = g % head_t;
                    rope = in_head + rope_t >= head_t;
                    r = in_head + rope_t - head_t;
                } else {
                    r = (g - q_tiles) % idx_head_t;
                    rope = r < rope_t;
                }
                if (rope) {
                    scale_tile<tokens>(CB_MM, j, CB_SCALE_Q, CB_TMP);
                    cb_tmp.wait_front(1);
                    rope_tile<rope_t>(CB_TMP, 0, r, CB_Q_OUT);
                    cb_tmp.pop_front(1);
                } else {
                    scale_tile<tokens>(CB_MM, j, CB_SCALE_Q, CB_Q_OUT);
                }
            }
            cb_mm.pop_front(num_q);
            cb_sq.pop_front(1);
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
                rms_scale<kv_lora_t, tokens>(CB_KV, CB_SCALE_KV, inv_kv_bits, eps_bits);
                cb_skv.wait_front(1);
                cb_gamma.wait_front(num_latent);
            }
            uint32_t g = 0;
            for (uint32_t s = 0; s < num_kv; ++s) {
                const uint32_t v = kv[s];
                if (v < kv_lora_t) {
                    binary_tile<Bin::Mul>(CB_KV, v, CB_GAMMA, g++, CB_TMP);
                    cb_tmp.wait_front(1);
                    scale_tile<tokens>(CB_TMP, 0, CB_SCALE_KV, CB_KV_OUT);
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

        // ---- phase 2: the indexer key (LayerNorm, then RoPE on the leading rope tiles) ----
        if constexpr (ik_t > 0) {
            if (num_ik > 0) {
                CircularBuffer cb_ik(CB_IK), cb_ikn(CB_IKN), cb_ones(CB_ONES), cb_mean(CB_MEAN), cb_kc(CB_KC),
                    cb_sik(CB_SCALE_IK), cb_a(CB_ROT);  // CB_ROT: free until rope_tile (CB_A's pair stays aligned)
                cb_ik.wait_front(ik_t);
                cb_ones.wait_front(1);
                // mean: row 0 of sum_t k_t @ ONES is the row's sum in every column
                reconfig_full_operand(CB_ONES, CB_IK);
                pack_reconfig_data_format<true>(CB_MEAN);
                matmul_init(CB_IK, CB_ONES, /*transpose=*/0);
                cb_mean.reserve_back(1);
                tile_regs_acquire();
                for (uint32_t u = 0; u < ik_t; ++u) {
                    matmul_tiles(CB_IK, CB_ONES, u, 0, 0);
                }
                binop_with_scalar_tile_init();
                mul_unary_tile(0, inv_ik_bits);
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_MEAN);
                tile_regs_release();
                cb_mean.push_back(1);
                cb_mean.wait_front(1);
                for (uint32_t u = 0; u < ik_t; ++u) {
                    binary_tile<Bin::Sub>(CB_IK, u, CB_MEAN, 0, CB_KC);
                }
                cb_mean.pop_front(1);
                cb_kc.wait_front(ik_t);
                rms_scale<ik_t, tokens>(CB_KC, CB_SCALE_IK, inv_ik_bits, ik_eps_bits);
                cb_sik.wait_front(1);
                cb_ikn.wait_front(2 * ik_t);
                for (uint32_t s = 0; s < num_ik; ++s) {
                    const uint32_t u = ik[s];
                    scale_tile<tokens>(CB_KC, u, CB_SCALE_IK, CB_TMP);
                    cb_tmp.wait_front(1);
                    binary_tile<Bin::Mul>(CB_TMP, 0, CB_IKN, u, CB_ROT);
                    cb_tmp.pop_front(1);
                    cb_a.wait_front(1);
                    if (u < rope_t) {
                        binary_tile<Bin::Add>(CB_ROT, 0, CB_IKN, ik_t + u, CB_TMP);
                        cb_a.pop_front(1);
                        cb_tmp.wait_front(1);
                        rope_tile<rope_t>(CB_TMP, 0, u, CB_IK_OUT);
                        cb_tmp.pop_front(1);
                    } else {
                        binary_tile<Bin::Add>(CB_ROT, 0, CB_IKN, ik_t + u, CB_IK_OUT);
                        cb_a.pop_front(1);
                    }
                }
                cb_ikn.pop_front(2 * ik_t);
                cb_sik.pop_front(1);
                cb_kc.pop_front(ik_t);
                if constexpr (tokens == 1) {
                    cb_ones.pop_front(1);
                }
                cb_ik.pop_front(ik_t);
            }
        }

        cb_cs.pop_front(2 * rope_t);
        cb_trans.pop_front(1);
        if constexpr (tokens > 1) {
            CircularBuffer(CB_IDENT).pop_front(1);
            CircularBuffer(CB_ONES).pop_front(1);
        }
    }

    // ---- phase 3: absorb ----
    if constexpr (absorb) {
        if (num_a > 0) {
            CircularBuffer cb_qn(CB_QN), cb_wuk(CB_WUK), cb_out(CB_A_OUT);
            cb_wuk.wait_front(nope_t * t_a);
            for (uint32_t j = 0; j < num_a; ++j) {
                cb_qn.wait_front(nope_t);
                reconfig_full_operand(CB_WUK, CB_QN);
                pack_reconfig_data_format<true>(CB_A_OUT);
                matmul_init(CB_QN, CB_WUK, /*transpose=*/0);
                cb_out.reserve_back(1);
                tile_regs_acquire();
                for (uint32_t k = 0; k < nope_t; ++k) {
                    // core-sharded W_uk: the shard is [nope_t, t_a] tiles row major (k-major)
                    matmul_tiles(CB_QN, CB_WUK, k, wuk_local ? k * t_a + j : j * nope_t + k, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_tile(0, CB_A_OUT);
                tile_regs_release();
                cb_out.push_back(1);
                cb_qn.pop_front(nope_t);
            }
            cb_wuk.pop_front(nope_t * t_a);
        }
    }
}
