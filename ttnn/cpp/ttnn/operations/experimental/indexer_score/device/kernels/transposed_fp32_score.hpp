// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "api/compute/transpose.h"

// The 4-bit query fits LoFi SrcA, and the 8-bit key fits LoFi SrcB.
// The signed learned gate and its head reduction keep the caller's HiFi2.
/** matmul_block_init with the qk matmul's own fidelity (matmul.h's, MATH_FIDELITY -> ckernel::MathFidelity::LoFi). */
inline void qk_matmul_init_t(uint32_t in0_cb, uint32_t in1_cb, uint32_t ct_dim, uint32_t rt_dim, uint32_t kt_dim) {
    state_configure(in1_cb, in0_cb, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul_init(in0_cb, in1_cb, 1 /*transpose*/, ct_dim, rt_dim, kt_dim)));
    MATH((llk_math_matmul_init<ckernel::MathFidelity::LoFi, MM_THROTTLE>(
        in0_cb, in1_cb, 1 /*transpose*/, ct_dim, rt_dim)));
    MATH((throttled_mop_status = 0));
}

/** matmul_block with the qk matmul's own fidelity (matmul.h's, the dynamic throttle included). */
inline void qk_matmul_t(
    uint32_t in0_cb,
    uint32_t in1_cb,
    uint32_t in0_tile,
    uint32_t in1_tile,
    uint32_t ct_dim,
    uint32_t rt_dim,
    uint32_t kt_dim) {
    state_configure(in1_cb, in0_cb, __builtin_LINE());
    UNPACK((llk_unpack_AB_matmul(in0_cb, in1_cb, in0_tile, in1_tile, ct_dim, rt_dim, kt_dim)));
#ifdef TRISC_MATH
    volatile std::uint32_t mm_throttle_en = *(throttle_ptr) % 2;
    if (mm_throttle_en) {
        if (throttled_mop_status != 1) {
            llk_math_matmul_init<ckernel::MathFidelity::LoFi, MM_THROTTLE_MAX>(in0_cb, in1_cb, 1, ct_dim, rt_dim);
            throttled_mop_status = 1;
        }
        llk_math_matmul<ckernel::MathFidelity::LoFi, MM_THROTTLE_MAX>(0, ct_dim, rt_dim);
    } else {
        if (throttled_mop_status != 0) {
            llk_math_matmul_init<ckernel::MathFidelity::LoFi, MM_THROTTLE>(in0_cb, in1_cb, 1, ct_dim, rt_dim);
            throttled_mop_status = 0;
        }
        llk_math_matmul<ckernel::MathFidelity::LoFi, MM_THROTTLE>(0, ct_dim, rt_dim);
    }
#endif
}

inline void transposed_fp32_score(uint32_t row, uint32_t slot) {
    static_assert(k_tiles_per_unit == 1 && q_tiles_per_unit == 1 && num_heads == 32 && head_dim_tiles == 4);
    constexpr uint32_t heads_per_pass = 4;  // half-sync FP32 DEST
    CircularBuffer qk(cb_qk);
    reconfig_data_format(cb_q, cb_k);
    pack_reconfig_data_format(cb_qk);
    pack_reconfig_l1_acc(0);
    qk_matmul_init_t(cb_k, cb_q, heads_per_pass, 1, head_dim_tiles);
    pack_relu_config(ReluConfig::zero());
    qk.reserve_back(num_heads);
    for (uint32_t h = 0; h < num_heads; h += heads_per_pass) {
        tile_regs_acquire();
        for (uint32_t d = 0; d < head_dim_tiles; ++d) {
            qk_matmul_t(cb_k, cb_q, d, (row * head_dim_tiles + d) * num_heads + h, heads_per_pass, 1, head_dim_tiles);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t j = 0; j < heads_per_pass; ++j) {
            PACK((llk_matmul_pack<DST_ACCUM_MODE, true, PackMode::Default>(j, cb_qk, 1, h + j)));
        }
        tile_regs_release();
    }
    qk.push_back(num_heads);
    qk.wait_front(num_heads);

    // [keys, queries] times one signed gate per query. Accumulate all heads in order.
    constexpr uint32_t cb_transposed = cb_q_gated;
    CircularBuffer transposed(cb_transposed);
    transposed.reserve_back(1);
    pack_relu_config(ReluConfig::none());
    reconfig_data_format(cb_qk, cb_w);
    pack_reconfig_data_format(cb_transposed);
    mul_bcast_rows_init(cb_qk, cb_w);
    MATH((llk_math_eltwise_binary_init<ckernel::EltwiseBinaryType::ELWMUL, ckernel::BroadcastType::ROW, MATH_FIDELITY>(
        cb_qk, cb_w, 1 /*acc_to_dest*/)));
    tile_regs_acquire();
    for (uint32_t h = 0; h < num_heads; ++h) {
        mul_tiles_bcast_rows(cb_qk, cb_w, h, row * num_heads + h, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_transposed);
    tile_regs_release();
    transposed.push_back(1);
    qk.pop_front(num_heads);

    // Transpose both face positions and values back to [queries, keys], then pack BF16.
    transposed.wait_front(1);
    reconfig_data_format_srca(cb_transposed);
    pack_reconfig_data_format(cb_acc_strip);
    state_configure(cb_transposed, __builtin_LINE());
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE>(
        true /*transpose_of_faces*/, true /*within_face_16x16_transpose*/, cb_transposed)));
    MATH((llk_math_eltwise_unary_datacopy_init<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(cb_transposed)));
    tile_regs_acquire();
    UNPACK((llk_unpack_A<BroadcastType::NONE, false>(cb_transposed, 0)));
    MATH((llk_math_eltwise_unary_datacopy<DataCopyType::A2D, DST_ACCUM_MODE, BroadcastType::NONE>(0, cb_transposed)));
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(0, cb_acc_strip, slot);
    tile_regs_release();
    transposed.pop_front(1);
    reconfig_data_format_srca(cb_mask);
}
