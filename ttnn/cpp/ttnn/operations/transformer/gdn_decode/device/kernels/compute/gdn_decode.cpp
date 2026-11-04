// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for gdn_decode, one T=1 gated delta rule step per work unit (user b, head j, V-column tile vt):
//
//   kh    = k @ h                     qh = q @ h                     qk = q . k
//   delta = v - exp(g) * kh
//   o     = exp(g) * qh + beta * qk * delta
//   h     = exp(g) * h + k^T (beta * delta)
//
// Vectors sit in row 0 of their tiles (zeros elsewhere), so a row-0 vector times h is a plain tile matmul.
// The matmuls run on the FPU; everything else, including the whole state update, runs on the SFPU in fp32.
// The FPU reads only 19-bit sources, so the state the SFPU reads comes from cb_h32, an fp32 unpack-to-dest
// view of the same L1 as cb_h.
//
// Runtime args: 0  num_units
// Compile-time args: 0  Kt

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/exp.h"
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

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    const uint32_t num_units = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_k, cb_h, cb_kh);

    for (uint32_t u = 0; u < num_units; u++) {
        CircularBuffer(cb_q).wait_front(Kt);
        CircularBuffer(cb_k).wait_front(Kt);
        CircularBuffer(cb_kc).wait_front(Kt);
        CircularBuffer(cb_h).wait_front(Kt);

        // kh = k @ h, qh = q @ h, qk = q @ k^T (k^T is the kc column, so qk lands in [0,0])
        matmul_row(cb_k, cb_h, cb_kh, Kt);
        matmul_row(cb_q, cb_h, cb_qh, Kt);
        matmul_row(cb_q, cb_kc, cb_qk, Kt);
        CircularBuffer(cb_q).pop_front(Kt);
        CircularBuffer(cb_k).pop_front(Kt);
        CircularBuffer(cb_h).pop_front(Kt);

        // Broadcast the scalars to whole tiles: decay = exp(g), beta, beta * qk
        CircularBuffer(cb_g).wait_front(1);
        CircularBuffer(cb_beta).wait_front(1);
        CircularBuffer(cb_qk).wait_front(1);
        CircularBuffer(cb_decay).reserve_back(1);
        CircularBuffer(cb_beta_f).reserve_back(1);
        CircularBuffer(cb_bqk).reserve_back(1);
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
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_decay);
        pack_tile(1, cb_beta_f);
        pack_tile(2, cb_bqk);
        tile_regs_release();
        CircularBuffer(cb_decay).push_back(1);
        CircularBuffer(cb_beta_f).push_back(1);
        CircularBuffer(cb_bqk).push_back(1);
        CircularBuffer(cb_g).pop_front(1);
        CircularBuffer(cb_beta).pop_front(1);
        CircularBuffer(cb_qk).pop_front(1);

        // delta = v - decay * kh;  o = decay * qh + bqk * delta;  bdelta = beta * delta
        CircularBuffer(cb_v).wait_front(1);
        CircularBuffer(cb_kh).wait_front(1);
        CircularBuffer(cb_qh).wait_front(1);
        CircularBuffer(cb_decay).wait_front(1);
        CircularBuffer(cb_beta_f).wait_front(1);
        CircularBuffer(cb_bqk).wait_front(1);
        CircularBuffer(cb_o).reserve_back(1);
        CircularBuffer(cb_bdelta).reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_v);
        copy_tile(cb_v, 0, 0);
        copy_tile(cb_kh, 0, 1);
        copy_tile(cb_decay, 0, 2);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);
        sub_binary_tile_init();
        sub_binary_tile(0, 1, 0);  // dst0 = delta
        copy_init(cb_qh);
        copy_tile(cb_qh, 0, 1);
        copy_tile(cb_bqk, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(1, 2, 1);  // dst1 = decay * qh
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
        CircularBuffer(cb_beta_f).pop_front(1);
        CircularBuffer(cb_bqk).pop_front(1);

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
        CircularBuffer(cb_kc).pop_front(Kt);
        CircularBuffer(cb_h32).pop_front(Kt);
        CircularBuffer(cb_bdelta).pop_front(1);
        CircularBuffer(cb_decay).pop_front(1);
    }
}
