// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for gdn_decode, one T=1 gated delta rule step per work unit (user b, head j, V-column tile vt).
// q and k arrive raw; the l2 norm and q's scale enter as scalars on the products:
//
//   rq    = scale / sqrt(q . q + eps)     rk = 1 / sqrt(k . k + eps)
//
//   kh    = k @ h                     qh = q @ h                     qk = q . k        (raw q and k)
//   delta = v - decay_k * kh                                          decay_k = exp(g) * rk
//   o     = decay_q * qh + bqk * delta                                decay_q = exp(g) * rq, bqk = beta * qk * rq * rk
//   h     = exp(g) * h + k^T (beta_f * delta)                         beta_f  = beta * rk
//
// The norms ride on scalars that are multiplied in anyway, so k @ h, q @ h, q . k and the row work of delta and o
// are the same as without them; the norms only add q . q, k . k and a few multiplies of whole-tile scalars.
//
// Vectors sit in row 0 of their tiles (zeros elsewhere), so a row-0 vector times h is a plain tile matmul.
// The matmuls run on the FPU; everything else, including the whole state update, runs on the SFPU in fp32.
// The FPU reads only 19-bit sources, so the state the SFPU reads comes from cb_h32, an fp32 unpack-to-dest
// view of the same L1 as cb_h.
//
// The norms and every scalar above depend on (user, head) only, so they are made once per head, at its first unit
// on the core, and kept for the head's other V-column tiles.
//
// raw_gates: the reader gives the raw a, dt_bias, neg_exp_A and b of the head (cb_gates), and the gates are made
// here first, in fp32: beta = sigmoid(b), g = neg_exp_A * softplus(a + dt_bias). They go to cb_g and cb_beta as
// whole tiles, which the rest reads as it reads the reader's g and beta (element [0,0]).
//
// Runtime args: 0  num_units   1  first_vt (vt of the core's first unit)
// Compile-time args: 0  Kt   1  scale (fp32 bits)   2  eps (fp32 bits)   3  Vt   4  raw_gates

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

// Reader inputs
constexpr uint32_t cb_q = tt::CBIndex::c_0;     // Kt tiles, q_j in row 0
constexpr uint32_t cb_k = tt::CBIndex::c_1;     // Kt tiles, k_j in row 0
constexpr uint32_t cb_kc = tt::CBIndex::c_2;    // Kt tiles, k_j in column 0
constexpr uint32_t cb_v = tt::CBIndex::c_3;     // v_j[vt] in row 0
constexpr uint32_t cb_g = tt::CBIndex::c_4;     // g_j at [0,0]
constexpr uint32_t cb_beta = tt::CBIndex::c_5;  // beta_j at [0,0]
constexpr uint32_t cb_h = tt::CBIndex::c_6;     // Kt state tiles, matmul view
constexpr uint32_t cb_h32 = tt::CBIndex::c_7;   // same tiles, fp32 view
constexpr uint32_t cb_qc = tt::CBIndex::c_8;    // Kt tiles, q_j in column 0
constexpr uint32_t cb_gates = tt::CBIndex::c_10;  // raw_gates: a, dt_bias, neg_exp_A, b at [0,0]
// Writer outputs
constexpr uint32_t cb_o = tt::CBIndex::c_16;      // o in row 0
constexpr uint32_t cb_h_out = tt::CBIndex::c_17;  // Kt updated state tiles
// Intermediates
constexpr uint32_t cb_kh = tt::CBIndex::c_24;      // k @ h, row 0
constexpr uint32_t cb_qh = tt::CBIndex::c_25;      // q @ h, row 0
constexpr uint32_t cb_qk = tt::CBIndex::c_26;      // q . k at [0,0]
constexpr uint32_t cb_decay = tt::CBIndex::c_27;   // exp(g), every element
constexpr uint32_t cb_beta_f = tt::CBIndex::c_28;  // beta, every element
constexpr uint32_t cb_bqk = tt::CBIndex::c_29;     // beta * qk, every element
constexpr uint32_t cb_bdelta = tt::CBIndex::c_30;  // beta * delta, row 0 (matmul operand)
constexpr uint32_t cb_sqnorm = tt::CBIndex::c_31;    // q . q (tile 0) and k . k (tile 1) at [0,0]
constexpr uint32_t cb_inv_norm = tt::CBIndex::c_23;  // rq, rk, rq * rk, every element
constexpr uint32_t cb_decay_k = tt::CBIndex::c_21;   // exp(g) * rk, every element (multiplies k @ h)
constexpr uint32_t cb_decay_q = tt::CBIndex::c_22;   // exp(g) * rq, every element (multiplies q @ h)

// Matmul maps in0 -> SrcB and in1 -> SrcA, so the source reconfig uses SrcOrder::Reverse.
inline void matmul_reconfig_and_init(uint32_t in0_cb, uint32_t in1_cb) {
    reconfig_data_format<SrcOrder::Reverse>(in0_cb, in1_cb);
    matmul_init(in0_cb, in1_cb);
}

inline void copy_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
}

// out = sum over kt of in0[kt] @ in1[kt]
inline void matmul_row(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t Kt) {
    CircularBuffer(out_cb).reserve_back(1);
    matmul_reconfig_and_init(in0_cb, in1_cb);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < Kt; kt++) {
        matmul_tiles(in0_cb, in1_cb, kt, kt, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, out_cb);
    tile_regs_release();
    CircularBuffer(out_cb).push_back(1);
}

// softplus(x) = log(1 + exp(x)), as ttnn's SOFTPLUS with beta 1 and threshold 20 (fp32 bits)
constexpr uint32_t SOFTPLUS_BETA = 0x3f800000;       // 1.0
constexpr uint32_t SOFTPLUS_THRESHOLD = 0x41a00000;  // 20.0

// raw_gates: g = neg_exp_A * softplus(a + dt_bias) into cb_g and beta = sigmoid(b) into cb_beta, whole tiles
inline void make_gates() {
    CircularBuffer(cb_gates).wait_front(4);
    CircularBuffer(cb_g).reserve_back(1);
    CircularBuffer(cb_beta).reserve_back(1);
    reconfig_data_format_srca(cb_gates);
    unary_bcast_init<BroadcastType::SCALAR>(cb_gates, cb_g);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 4; i++) {
        unary_bcast<BroadcastType::SCALAR>(cb_gates, i, i);  // dst0 a, dst1 dt_bias, dst2 neg_exp_A, dst3 b
    }
    unary_bcast_uninit<BroadcastType::SCALAR>(cb_gates);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);  // dst0 = a + dt_bias
    softplus_tile_init();
    softplus_tile(0, SOFTPLUS_BETA, SOFTPLUS_BETA, SOFTPLUS_THRESHOLD);
    mul_binary_tile_init();
    mul_binary_tile(0, 2, 0);  // dst0 = g
    sigmoid_tile_init();
    sigmoid_tile(3);  // dst3 = beta
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_g);
    pack_tile(3, cb_beta);
    tile_regs_release();
    CircularBuffer(cb_g).push_back(1);
    CircularBuffer(cb_beta).push_back(1);
    CircularBuffer(cb_gates).pop_front(4);
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t scale_bits = get_compile_time_arg_val(1);  // q scale, fp32 bits
    constexpr uint32_t eps_bits = get_compile_time_arg_val(2);    // l2 norm epsilon, fp32 bits
    constexpr uint32_t Vt = get_compile_time_arg_val(3);
    constexpr bool raw_gates = get_compile_time_arg_val(4) == 1;
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    const uint32_t first_vt = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_h, cb_kh);

    for (uint32_t u = 0; u < num_units; u++) {
        // Units of one head (vt = 0 .. Vt-1) come one after another; the head's scalars are made at its first
        // unit on this core and kept until its last.
        const uint32_t vt = (first_vt + u) % Vt;
        const bool head_start = u == 0 || vt == 0;
        const bool head_end = u + 1 == num_units || vt + 1 == Vt;

        if (head_start) {
            if constexpr (raw_gates) {
                make_gates();
            }
            CircularBuffer(cb_q).wait_front(Kt);
            CircularBuffer(cb_k).wait_front(Kt);
            CircularBuffer(cb_kc).wait_front(Kt);
            CircularBuffer(cb_qc).wait_front(Kt);

            // Squared norms q . q = q @ qc and k . k = k @ kc (tiles 0 and 1 of cb_sqnorm), and qk = q @ k^T
            // (k^T is the kc column), each a scalar at [0,0]
            matmul_row(cb_q, cb_qc, cb_sqnorm, Kt);
            matmul_row(cb_k, cb_kc, cb_sqnorm, Kt);
            matmul_row(cb_q, cb_kc, cb_qk, Kt);
            CircularBuffer(cb_qc).pop_front(Kt);

            // rq = scale * rsqrt(q . q + eps), rk = rsqrt(k . k + eps), and rq * rk, broadcast to whole tiles
            CircularBuffer(cb_sqnorm).wait_front(2);
            CircularBuffer(cb_inv_norm).reserve_back(3);
            reconfig_data_format_srca(cb_sqnorm);
            unary_bcast_init<BroadcastType::SCALAR>(cb_sqnorm, cb_inv_norm);
            tile_regs_acquire();
            unary_bcast<BroadcastType::SCALAR>(cb_sqnorm, 0, 0);
            unary_bcast<BroadcastType::SCALAR>(cb_sqnorm, 1, 1);
            unary_bcast_uninit<BroadcastType::SCALAR>(cb_sqnorm);
            binop_with_scalar_tile_init();
            add_unary_tile(0, eps_bits);
            add_unary_tile(1, eps_bits);
            rsqrt_tile_init();
            rsqrt_tile(0);
            rsqrt_tile(1);  // dst1 = rk
            binop_with_scalar_tile_init();
            mul_unary_tile(0, scale_bits);  // dst0 = rq
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 2);  // dst2 = rq * rk
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_inv_norm, 0);
            pack_tile(1, cb_inv_norm, 1);
            pack_tile(2, cb_inv_norm, 2);
            tile_regs_release();
            CircularBuffer(cb_inv_norm).push_back(3);
            CircularBuffer(cb_sqnorm).pop_front(2);

            // Broadcast the scalars to whole tiles: decay = exp(g), beta_f = beta * rk, bqk = beta * qk * rq * rk,
            // decay_k = exp(g) * rk
            CircularBuffer(cb_inv_norm).wait_front(3);
            CircularBuffer(cb_g).wait_front(1);
            CircularBuffer(cb_beta).wait_front(1);
            CircularBuffer(cb_qk).wait_front(1);
            CircularBuffer(cb_decay).reserve_back(1);
            CircularBuffer(cb_beta_f).reserve_back(1);
            CircularBuffer(cb_bqk).reserve_back(1);
            CircularBuffer(cb_decay_k).reserve_back(1);
            reconfig_data_format_srca(cb_g);
            unary_bcast_init<BroadcastType::SCALAR>(cb_g, cb_decay);
            tile_regs_acquire();
            unary_bcast<BroadcastType::SCALAR>(cb_g, 0, 0);
            unary_bcast<BroadcastType::SCALAR>(cb_beta, 0, 1);
            unary_bcast<BroadcastType::SCALAR>(cb_qk, 0, 2);
            unary_bcast_uninit<BroadcastType::SCALAR>(cb_g);
            exp_tile_init();
            exp_tile(0);
            mul_binary_tile_init();
            mul_binary_tile(2, 1, 2);  // dst2 = beta * qk
            copy_init(cb_inv_norm);
            copy_tile(cb_inv_norm, 2, 3);  // dst3 = rq * rk
            mul_binary_tile_init();
            mul_binary_tile(2, 3, 2);  // dst2 = bqk
            copy_init(cb_inv_norm);
            copy_tile(cb_inv_norm, 1, 3);  // dst3 = rk
            mul_binary_tile_init();
            mul_binary_tile(1, 3, 1);  // dst1 = beta_f = beta * rk
            mul_binary_tile(3, 0, 3);  // dst3 = decay_k = rk * exp(g)
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_decay);
            pack_tile(1, cb_beta_f);
            pack_tile(2, cb_bqk);
            pack_tile(3, cb_decay_k);
            tile_regs_release();
            CircularBuffer(cb_decay).push_back(1);
            CircularBuffer(cb_beta_f).push_back(1);
            CircularBuffer(cb_bqk).push_back(1);
            CircularBuffer(cb_decay_k).push_back(1);
            CircularBuffer(cb_g).pop_front(1);
            CircularBuffer(cb_beta).pop_front(1);
            CircularBuffer(cb_qk).pop_front(1);

            // decay_q = exp(g) * rq (no DST slot was left in the block above)
            CircularBuffer(cb_decay).wait_front(1);
            CircularBuffer(cb_decay_q).reserve_back(1);
            tile_regs_acquire();
            copy_init(cb_decay);
            copy_tile(cb_decay, 0, 0);
            copy_tile(cb_inv_norm, 0, 1);  // rq
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_decay_q);
            tile_regs_release();
            CircularBuffer(cb_decay_q).push_back(1);
            CircularBuffer(cb_inv_norm).pop_front(3);
        }

        // kh = k @ h, qh = q @ h of the raw q and k; the norms come in through decay_k and decay_q
        CircularBuffer(cb_h).wait_front(Kt);
        matmul_row(cb_k, cb_h, cb_kh, Kt);
        matmul_row(cb_q, cb_h, cb_qh, Kt);
        CircularBuffer(cb_h).pop_front(Kt);

        // delta = v - decay_k * kh;  o = decay_q * qh + bqk * delta;  bdelta = beta_f * delta
        CircularBuffer(cb_v).wait_front(1);
        CircularBuffer(cb_kh).wait_front(1);
        CircularBuffer(cb_qh).wait_front(1);
        CircularBuffer(cb_decay_k).wait_front(1);
        CircularBuffer(cb_decay_q).wait_front(1);
        CircularBuffer(cb_beta_f).wait_front(1);
        CircularBuffer(cb_bqk).wait_front(1);
        CircularBuffer(cb_o).reserve_back(1);
        CircularBuffer(cb_bdelta).reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_v);
        copy_tile(cb_v, 0, 0);
        copy_tile(cb_kh, 0, 1);
        copy_tile(cb_decay_k, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);  // dst0 = delta
        copy_init(cb_qh);
        copy_tile(cb_qh, 0, 1);
        copy_tile(cb_decay_q, 0, 2);
        copy_tile(cb_bqk, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);  // dst1 = decay_q * qh
        mul_binary_tile(3, 0, 3);  // dst3 = bqk * delta
        add_binary_tile_init();
        add_binary_tile(1, 3, 1);  // dst1 = o
        copy_init(cb_beta_f);
        copy_tile(cb_beta_f, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 3, 0);  // dst0 = bdelta
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(1, cb_o);
        pack_tile(0, cb_bdelta);
        tile_regs_release();
        CircularBuffer(cb_o).push_back(1);
        CircularBuffer(cb_bdelta).push_back(1);
        CircularBuffer(cb_v).pop_front(1);
        CircularBuffer(cb_kh).pop_front(1);
        CircularBuffer(cb_qh).pop_front(1);

        // h[kt] = decay * h[kt] + kc[kt] @ bdelta  (the matmul is the outer product k^T (beta * delta))
        CircularBuffer(cb_bdelta).wait_front(1);
        CircularBuffer(cb_h32).wait_front(Kt);
        CircularBuffer(cb_h_out).reserve_back(Kt);
        for (uint32_t kt = 0; kt < Kt; kt++) {
            tile_regs_acquire();
            matmul_reconfig_and_init(cb_kc, cb_bdelta);
            matmul_tiles(cb_kc, cb_bdelta, kt, 0, 0);
            copy_init(cb_h32);
            copy_tile(cb_h32, kt, 1);
            copy_tile(cb_decay, 0, 2);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_h_out, kt);
            tile_regs_release();
        }
        CircularBuffer(cb_h_out).push_back(Kt);
        CircularBuffer(cb_h32).pop_front(Kt);
        CircularBuffer(cb_bdelta).pop_front(1);

        // The head's last unit on this core: release its q, k, kc and scalars
        if (head_end) {
            CircularBuffer(cb_q).pop_front(Kt);
            CircularBuffer(cb_k).pop_front(Kt);
            CircularBuffer(cb_kc).pop_front(Kt);
            CircularBuffer(cb_decay).pop_front(1);
            CircularBuffer(cb_decay_k).pop_front(1);
            CircularBuffer(cb_decay_q).pop_front(1);
            CircularBuffer(cb_beta_f).pop_front(1);
            CircularBuffer(cb_bqk).pop_front(1);
        }
    }
}
