// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// GDN verify rows as one program (tt/fused/gdn_rows_scan.py), compute (fp32 dest). One work item per (user b, value
// head j).
//
// Per item:
//   1. conv: per column tile, sum of the four tap products in DST (the FPU's ELWMUL accumulates into DST on Blackhole:
//      upstream gdn_rows_scan's conv_silu, fp32 sum), bf16 once, SiLU, bf16 -> cb_conv (the reader cuts the rows);
//   2. gates over the whole packed a / b tile: beta = bf16(sigmoid(ab)) and g = bf16(neg_exp_A * softplus(ab +
//      dt_bias)) (the chain's bf16 outputs of sigmoid and of the g multiply; the add and softplus in fp32 as its fp32
//      add with the SOFTPLUS activation) -> cb_gall as fp32 tiles (g, beta) for the reader;
//   3. the recurrence: gdn_verify_grouped's compute (tt/fused/kernels/gdn_verify_grouped/compute.cpp) for one group of
//      Vt units (the whole head), token after token, copied op for op (token_scalars, the unit body): the same inputs
//      give its o and states bit for bit;
//   4. the gated norm on the head's o rows (fp32, assembled by the writer at their token-major rows): x^2, the row
//      sum (reduce helper) * 1/Dv + eps -> rsqrt (hc_stream_norm's steps), x * r, * w (row 0 broadcast), times
//      bf16(gate(z)) on the SFPU, bf16 once -> cb_outg.
//
// Runtime args: 0 first item  1 items
// Named compile-time args: the CB indices, Kt, Vt, tokens, conv_tiles, scale, eps, rms_eps (l2 / rms epsilon), inv_dv,
// softplus_beta, softplus_beta_recip, softplus_threshold (fp32 bits), gate_silu.

#include <cstdint>
#include "api/compile_time_args.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"

using namespace ckernel;
namespace ckl = compute_kernel_lib;

// conv / gates / gated norm
constexpr uint32_t cb_p = get_named_compile_time_arg_val("cb_p");
constexpr uint32_t cb_s = get_named_compile_time_arg_val("cb_s");
constexpr uint32_t cb_t = get_named_compile_time_arg_val("cb_t");
constexpr uint32_t cb_convsum = get_named_compile_time_arg_val("cb_convsum");
constexpr uint32_t cb_conv = get_named_compile_time_arg_val("cb_conv");
constexpr uint32_t cb_ab = get_named_compile_time_arg_val("cb_ab");
constexpr uint32_t cb_dtna = get_named_compile_time_arg_val("cb_dtna");
constexpr uint32_t cb_round = get_named_compile_time_arg_val("cb_round");
constexpr uint32_t cb_gall = get_named_compile_time_arg_val("cb_gall");
constexpr uint32_t cb_z = get_named_compile_time_arg_val("cb_z");
constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
constexpr uint32_t cb_orows = get_named_compile_time_arg_val("cb_orows");
constexpr uint32_t cb_sq = get_named_compile_time_arg_val("cb_sq");
constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
constexpr uint32_t cb_nrm = get_named_compile_time_arg_val("cb_nrm");
constexpr uint32_t cb_sig = get_named_compile_time_arg_val("cb_sig");
constexpr uint32_t cb_outg = get_named_compile_time_arg_val("cb_outg");
// the recurrence (gdn_verify's plan)
constexpr uint32_t cb_q = get_named_compile_time_arg_val("cb_q");
constexpr uint32_t cb_k = get_named_compile_time_arg_val("cb_k");
constexpr uint32_t cb_kc = get_named_compile_time_arg_val("cb_kc");
constexpr uint32_t cb_v = get_named_compile_time_arg_val("cb_v");
constexpr uint32_t cb_g = get_named_compile_time_arg_val("cb_g");
constexpr uint32_t cb_beta = get_named_compile_time_arg_val("cb_beta");
constexpr uint32_t cb_h = get_named_compile_time_arg_val("cb_h");
constexpr uint32_t cb_h32 = get_named_compile_time_arg_val("cb_h32");
constexpr uint32_t cb_qc = get_named_compile_time_arg_val("cb_qc");
constexpr uint32_t cb_hn = get_named_compile_time_arg_val("cb_hn");
constexpr uint32_t cb_hn32 = get_named_compile_time_arg_val("cb_hn32");
constexpr uint32_t cb_o = get_named_compile_time_arg_val("cb_o");
constexpr uint32_t cb_h_out = get_named_compile_time_arg_val("cb_h_out");
constexpr uint32_t cb_kh = get_named_compile_time_arg_val("cb_kh");
constexpr uint32_t cb_qh = get_named_compile_time_arg_val("cb_qh");
constexpr uint32_t cb_qk = get_named_compile_time_arg_val("cb_qk");
constexpr uint32_t cb_decay = get_named_compile_time_arg_val("cb_decay");
constexpr uint32_t cb_beta_f = get_named_compile_time_arg_val("cb_beta_f");
constexpr uint32_t cb_bqk = get_named_compile_time_arg_val("cb_bqk");
constexpr uint32_t cb_bdelta = get_named_compile_time_arg_val("cb_bdelta");
constexpr uint32_t cb_sqnorm = get_named_compile_time_arg_val("cb_sqnorm");
constexpr uint32_t cb_inv_norm = get_named_compile_time_arg_val("cb_inv_norm");
constexpr uint32_t cb_decay_k = get_named_compile_time_arg_val("cb_decay_k");
constexpr uint32_t cb_decay_q = get_named_compile_time_arg_val("cb_decay_q");

constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
constexpr uint32_t Vt = get_named_compile_time_arg_val("Vt");
constexpr uint32_t tokens = get_named_compile_time_arg_val("tokens");
constexpr uint32_t conv_tiles = get_named_compile_time_arg_val("conv_tiles");
constexpr uint32_t scale_bits = get_named_compile_time_arg_val("scale");
constexpr uint32_t eps_bits = get_named_compile_time_arg_val("eps");
constexpr uint32_t rms_eps_bits = get_named_compile_time_arg_val("rms_eps");
constexpr uint32_t inv_dv_bits = get_named_compile_time_arg_val("inv_dv");
constexpr uint32_t softplus_beta = get_named_compile_time_arg_val("softplus_beta");
constexpr uint32_t softplus_beta_recip = get_named_compile_time_arg_val("softplus_beta_recip");
constexpr uint32_t softplus_threshold = get_named_compile_time_arg_val("softplus_threshold");
constexpr uint32_t gate_silu = get_named_compile_time_arg_val("gate_silu");
constexpr uint32_t G = Vt;  // the whole head is one gdn_verify_grouped group
constexpr uint32_t HISTORY = 3;

// Once-per-item / once-per-token stages built for size, out of line: at k >= 2 the whole program at -O3 was over the
// kernel config buffer (72,928 B > 70,656 B on the Galaxy, 2026-12-01). The recurrence's inner tile loop stays -O3.
#define COLD __attribute__((noinline, optimize("Os")))

// ------------------------------------------------------------------------- helpers (gdn_verify_grouped's)
inline void matmul_reconfig_and_init(uint32_t in0_cb, uint32_t in1_cb) {
    reconfig_data_format<SrcOrder::Reverse>(in0_cb, in1_cb);
    matmul_init(in0_cb, in1_cb);
}

inline void copy_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
}

inline void matmul_row(uint32_t in0_cb, uint32_t in1_cb, uint32_t out_cb, uint32_t n) {
    CircularBuffer(out_cb).reserve_back(1);
    matmul_reconfig_and_init(in0_cb, in1_cb);
    tile_regs_acquire();
    for (uint32_t kt = 0; kt < n; kt++) {
        matmul_tiles(in0_cb, in1_cb, kt, kt, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(out_cb);
    pack_tile(0, out_cb);
    tile_regs_release();
    CircularBuffer(out_cb).push_back(1);
}

// Pack DST tile 0 into out_cb (one page, pushed).
inline void pack_one(uint32_t out_cb) {
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(out_cb).reserve_back(1);
    pack_reconfig_data_format(out_cb);
    pack_tile(0, out_cb);
    tile_regs_release();
    CircularBuffer(out_cb).push_back(1);
}

// ------------------------------------------------------------------------- 1. conv
COLD void conv_silu() {
    for (uint32_t c = 0; c < conv_tiles; ++c) {
        CircularBuffer(cb_p).wait_front(1);
        CircularBuffer(cb_s).wait_front(HISTORY);
        CircularBuffer(cb_t).wait_front(4);
        tile_regs_acquire();
        reconfig_data_format(cb_s, cb_t);
        mul_bcast_rows_init_short(cb_s, cb_t);
        for (uint32_t s = 0; s < HISTORY; ++s) {
            mul_tiles_bcast_rows(cb_s, cb_t, s, s, 0);  // accumulates into DST 0: window[i + s] * tap s
        }
        reconfig_data_format(cb_p, cb_t);
        mul_bcast_rows_init_short(cb_p, cb_t);
        mul_tiles_bcast_rows(cb_p, cb_t, 0, HISTORY, 0);  // + input i * tap 3
        pack_one(cb_convsum);                             // the conv sum, bf16 once
        CircularBuffer(cb_p).pop_front(1);
        CircularBuffer(cb_s).pop_front(HISTORY);
        CircularBuffer(cb_t).pop_front(4);

        CircularBuffer(cb_convsum).wait_front(1);
        tile_regs_acquire();
        copy_init(cb_convsum);
        copy_tile(cb_convsum, 0, 0);
        silu_tile_init();
        silu_tile(0);
        pack_one(cb_conv);
        CircularBuffer(cb_convsum).pop_front(1);
    }
}

// ------------------------------------------------------------------------- 2. gates
// DST 0 -> bf16 (cb_round) -> back into DST 0 -> fp32 page of cb_gall (not pushed: the caller pushes both).
inline void round_to_gall(uint32_t gall_tile) {
    pack_one(cb_round);
    CircularBuffer(cb_round).wait_front(1);
    tile_regs_acquire();
    copy_init(cb_round);
    copy_tile(cb_round, 0, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_gall);
    pack_tile(0, cb_gall, gall_tile);
    tile_regs_release();
    CircularBuffer(cb_round).pop_front(1);
}

COLD void gates() {
    CircularBuffer(cb_ab).wait_front(1);
    CircularBuffer(cb_gall).reserve_back(2);
    // g = bf16(neg_exp_A * softplus(ab + dt_bias)): fp32 add and softplus (the chain's fp32 add with SOFTPLUS), the
    // multiply's bf16 output
    tile_regs_acquire();
    copy_init(cb_ab);
    copy_tile(cb_ab, 0, 0);
    copy_init(cb_dtna);
    copy_tile(cb_dtna, 0, 1);
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    softplus_tile_init();
    softplus_tile(0, softplus_beta, softplus_beta_recip, softplus_threshold);
    copy_init(cb_dtna);
    copy_tile(cb_dtna, 1, 1);
    mul_binary_tile_init();
    mul_binary_tile(1, 0, 0);  // neg_exp_A * softplus, the chain's operand order
    round_to_gall(0);
    // beta = bf16(sigmoid(b))
    tile_regs_acquire();
    copy_init(cb_ab);
    copy_tile(cb_ab, 0, 0);
    sigmoid_tile_init();
    sigmoid_tile(0);
    round_to_gall(1);
    CircularBuffer(cb_gall).push_back(2);
    CircularBuffer(cb_ab).pop_front(1);
}

// ------------------------------------------------------------------------- 3. the recurrence (gdn_verify_grouped)
COLD void token_scalars() {
    CircularBuffer(cb_q).wait_front(Kt);
    CircularBuffer(cb_k).wait_front(Kt);
    CircularBuffer(cb_kc).wait_front(Kt);
    CircularBuffer(cb_qc).wait_front(Kt);

    matmul_row(cb_q, cb_qc, cb_sqnorm, Kt);
    matmul_row(cb_k, cb_kc, cb_sqnorm, Kt);
    matmul_row(cb_q, cb_kc, cb_qk, Kt);
    CircularBuffer(cb_qc).pop_front(Kt);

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
    rsqrt_tile(1);
    binop_with_scalar_tile_init();
    mul_unary_tile(0, scale_bits);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 2);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_inv_norm);
    pack_tile(0, cb_inv_norm, 0);
    pack_tile(1, cb_inv_norm, 1);
    pack_tile(2, cb_inv_norm, 2);
    tile_regs_release();
    CircularBuffer(cb_inv_norm).push_back(3);
    CircularBuffer(cb_sqnorm).pop_front(2);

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
    mul_binary_tile(2, 1, 2);
    copy_init(cb_inv_norm);
    copy_tile(cb_inv_norm, 2, 3);
    mul_binary_tile_init();
    mul_binary_tile(2, 3, 2);
    copy_init(cb_inv_norm);
    copy_tile(cb_inv_norm, 1, 3);
    mul_binary_tile_init();
    mul_binary_tile(1, 3, 1);
    mul_binary_tile(3, 0, 3);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_decay);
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

    CircularBuffer(cb_decay).wait_front(1);
    CircularBuffer(cb_decay_q).reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_decay);
    copy_tile(cb_decay, 0, 0);
    copy_tile(cb_inv_norm, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(cb_decay_q);
    pack_tile(0, cb_decay_q);
    tile_regs_release();
    CircularBuffer(cb_decay_q).push_back(1);
    CircularBuffer(cb_inv_norm).pop_front(3);
}

inline void recurrence() {
    for (uint32_t t = 0; t < tokens; t++) {
        const uint32_t state = t == 0 ? cb_h : cb_hn;
        const uint32_t state32 = t == 0 ? cb_h32 : cb_hn32;
        const bool next_token_reads_it = t + 1 < tokens;

        token_scalars();

        for (uint32_t g = 0; g < G; g++) {
            CircularBuffer(state).wait_front(Kt);
            matmul_row(cb_k, state, cb_kh, Kt);
            matmul_row(cb_q, state, cb_qh, Kt);
            CircularBuffer(state).pop_front(Kt);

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
            sub_binary_tile(0, 1, 0);
            copy_init(cb_qh);
            copy_tile(cb_qh, 0, 1);
            copy_tile(cb_decay_q, 0, 2);
            copy_tile(cb_bqk, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(1, 2, 1);
            mul_binary_tile(3, 0, 3);
            add_binary_tile_init();
            add_binary_tile(1, 3, 1);
            copy_init(cb_beta_f);
            copy_tile(cb_beta_f, 0, 3);
            mul_binary_tile_init();
            mul_binary_tile(0, 3, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_o);
            pack_tile(1, cb_o);
            pack_tile(0, cb_bdelta);
            tile_regs_release();
            CircularBuffer(cb_o).push_back(1);
            CircularBuffer(cb_bdelta).push_back(1);
            CircularBuffer(cb_v).pop_front(1);
            CircularBuffer(cb_kh).pop_front(1);
            CircularBuffer(cb_qh).pop_front(1);

            CircularBuffer(cb_bdelta).wait_front(1);
            CircularBuffer(state32).wait_front(Kt);
            CircularBuffer(cb_h_out).reserve_back(Kt);
            if (next_token_reads_it) {
                CircularBuffer(cb_hn).reserve_back(Kt);
                CircularBuffer(cb_hn32).reserve_back(Kt);
            }
            for (uint32_t kt = 0; kt < Kt; kt++) {
                tile_regs_acquire();
                matmul_reconfig_and_init(cb_kc, cb_bdelta);
                matmul_tiles(cb_kc, cb_bdelta, kt, 0, 0);
                copy_init(state32);
                copy_tile(state32, kt, 1);
                copy_tile(cb_decay, 0, 2);
                mul_binary_tile_init();
                mul_binary_tile(1, 2, 1);
                add_binary_tile_init();
                add_binary_tile(0, 1, 0);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_h_out);
                pack_tile(0, cb_h_out, kt);
                if (next_token_reads_it) {
                    pack_tile(0, cb_hn, kt);
                }
                tile_regs_release();
            }
            CircularBuffer(cb_h_out).push_back(Kt);
            if (next_token_reads_it) {
                CircularBuffer(cb_hn).push_back(Kt);
                CircularBuffer(cb_hn32).push_back(Kt);
            }
            CircularBuffer(state32).pop_front(Kt);
            CircularBuffer(cb_bdelta).pop_front(1);
        }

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

// ------------------------------------------------------------------------- 4. the gated norm
COLD void gated_norm() {
    CircularBuffer(cb_orows).wait_front(Vt);
    // x^2 (FPU, the fp32 rows read as TF32, as a matmul / rms_norm reads them)
    reconfig_data_format(cb_orows, cb_orows);
    pack_reconfig_data_format(cb_sq);
    mul_tiles_init(cb_orows, cb_orows);
    CircularBuffer(cb_sq).reserve_back(Vt);
    for (uint32_t c = 0; c < Vt; ++c) {
        tile_regs_acquire();
        mul_tiles(cb_orows, cb_orows, c, c, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
    }
    CircularBuffer(cb_sq).push_back(Vt);
    // r = 1 / sqrt(sum / Dv + eps) per row (hc_stream_norm's final chunk)
    ckl::reduce<
        PoolType::SUM,
        ReduceDim::REDUCE_ROW,
        cb_sq,
        cb_scaler,
        cb_r,
        ckl::ReduceInputPolicy::BulkWaitBulkPop,
        ckl::ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT,
        ReduceFp32Mode::Fast>(
        ckl::ReduceInputBlockShape::row(Vt),
        ckl::ReduceInputMemoryLayout::contiguous(),
        ckl::NoAccumulation{},
        [](uint32_t dst) {
            binop_with_scalar_tile_init();
            mul_unary_tile(dst, inv_dv_bits);
            add_unary_tile(dst, rms_eps_bits);
            rsqrt_tile_init();
            rsqrt_tile<true>(dst);
        });

    // nrm = x * r (r broadcast along the columns)
    CircularBuffer(cb_r).wait_front(1);
    reconfig_data_format(cb_orows, cb_r);
    pack_reconfig_data_format(cb_nrm);
    mul_bcast_cols_init_short(cb_orows, cb_r);
    CircularBuffer(cb_nrm).reserve_back(Vt);
    for (uint32_t c = 0; c < Vt; ++c) {
        tile_regs_acquire();
        mul_tiles_bcast_cols(cb_orows, cb_r, c, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_nrm);
        tile_regs_release();
    }
    CircularBuffer(cb_nrm).push_back(Vt);
    CircularBuffer(cb_r).pop_front(1);
    CircularBuffer(cb_orows).pop_front(Vt);

    // sig = bf16(gate(z)) (the chain's sigmoid / silu output)
    CircularBuffer(cb_z).wait_front(Vt);
    CircularBuffer(cb_sig).reserve_back(Vt);
    copy_init(cb_z);
    pack_reconfig_data_format(cb_sig);
    for (uint32_t c = 0; c < Vt; ++c) {
        tile_regs_acquire();
        copy_tile(cb_z, c, 0);
        if constexpr (gate_silu) {
            silu_tile_init();
            silu_tile(0);
        } else {
            sigmoid_tile_init();
            sigmoid_tile(0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sig);
        tile_regs_release();
    }
    CircularBuffer(cb_sig).push_back(Vt);
    CircularBuffer(cb_z).pop_front(Vt);

    // gated = bf16((nrm * w) * sig): the weight row broadcast on the FPU, the gate on the SFPU, fp32 in between
    CircularBuffer(cb_nrm).wait_front(Vt);
    CircularBuffer(cb_sig).wait_front(Vt);
    CircularBuffer(cb_outg).reserve_back(Vt);
    for (uint32_t c = 0; c < Vt; ++c) {
        tile_regs_acquire();
        reconfig_data_format(cb_nrm, cb_w);
        mul_bcast_rows_init_short(cb_nrm, cb_w);
        mul_tiles_bcast_rows(cb_nrm, cb_w, c, c, 0);
        copy_init(cb_sig);
        copy_tile(cb_sig, c, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_outg);
        pack_tile(0, cb_outg);
        tile_regs_release();
    }
    CircularBuffer(cb_outg).push_back(Vt);
    CircularBuffer(cb_nrm).pop_front(Vt);
    CircularBuffer(cb_sig).pop_front(Vt);
}

void kernel_main() {
    const uint32_t items = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup(cb_s, cb_t, cb_convsum);
    CircularBuffer(cb_w).wait_front(Vt);    // the norm weight, the gate constants and the reduce scaler: the
    CircularBuffer(cb_dtna).wait_front(2);  // reader's, kept for the whole launch
    CircularBuffer(cb_scaler).wait_front(1);

    for (uint32_t item = 0; item < items; ++item) {
        conv_silu();
        gates();
        recurrence();
        gated_norm();
    }
    CircularBuffer(cb_w).pop_front(Vt);
    CircularBuffer(cb_dtna).pop_front(2);
    CircularBuffer(cb_scaler).pop_front(1);
}
