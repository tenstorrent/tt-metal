// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// TRISC compute kernel for ct2_p6_self_sdpa_fill (B * KV = 36/40 cores, 1 (b, kh) GQA group per core):
// 1) Packs V -> BFP8 (cb_v_bfp8) for self_v_cache fill (keeps BF16 cb_v_in for SDPA).
// 2) Applies FP32-DST RMSNorm + Llama RoPE to K -> packs BOTH BFP8 (cb_k_bfp8) and BF16 (cb_k_bf16).
// 3) For each of G query heads: applies FP32-DST RMSNorm + Llama RoPE + scale -> 1-tile causal SDPA -> cb_out!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {
inline void ct2_mad_rsqrt_init() {
    sfpi::vConstIntPrgm0 = 0x5f0b3892;
    sfpi::vConstFloatPrgm1 = 1.89099014875f;
}

template <int ITERATIONS = 8>
inline void calculate_ct2_mad_rsqrt(uint32_t inv_d_bits, uint32_t eps_bits) {
    sfpi::vFloat inv_d = Converter::as_float(inv_d_bits);
    sfpi::vFloat eps = Converter::as_float(eps_bits);
    sfpi::vFloat half = 0.5f;
    sfpi::vFloat three_half = 1.5f;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0] * inv_d + eps;
        sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
        sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm0 - i);
        sfpi::vFloat c = x * y;
        sfpi::vFloat t = sfpi::vConstFloatPrgm1 + (-y) * c;
        y = y * t;
        sfpi::vFloat neg_hx = -(x * half);
        sfpi::vFloat y2 = y * y;
        sfpi::dst_reg[0] = y * (three_half + neg_hx * y2);
        sfpi::dst_reg++;
    }
}

template <int ITERATIONS = 8>
inline void calculate_ct2_fast_recip_pos() {
    sfpi::vFloat two = 2.0f;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat y = sfpi::approx_recip(x);
        y = y * (two + (-x) * y);
        sfpi::dst_reg[0] = y * (two + (-x) * y);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

FORCE_INLINE void ct2_mad_rsqrt_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::ct2_mad_rsqrt_init));
}

FORCE_INLINE void ct2_mad_rsqrt_col0(uint32_t idst, uint32_t inv_d_bits, uint32_t eps_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_mad_rsqrt, (8), idst, VectorMode::C, inv_d_bits, eps_bits));
}

FORCE_INLINE void ct2_fast_recip_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>([]() {}));
}

FORCE_INLINE void ct2_fast_recip_col0(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_fast_recip_pos, (8), idst, VectorMode::C));
}

FORCE_INLINE void rmsnorm_rope_4tiles(
    uint32_t cb_in,
    uint32_t in_off,
    uint32_t cb_w,
    uint32_t cb_cos,
    uint32_t cb_sin,
    uint32_t cb_tm,
    uint32_t cb_scaler,
    uint32_t cb_tmp1,
    uint32_t cb_inv_rms,
    uint32_t cb_tmp,
    uint32_t cb_norm,
    uint32_t cb_rot,
    uint32_t cb_out_bf16,
    uint32_t cb_out_bfp8,
    bool pack_bfp8,
    bool apply_scale,
    uint32_t inv_hd_bits,
    uint32_t eps_bits,
    uint32_t scale_bits) {
    // 1. x2sum = sum_{c=0..3} in[c]^2 -> cb_tmp1
    pack_reconfig_data_format(cb_tmp1);
    mul_init(cb_in, cb_in);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4u; ++c) {
        mul_tiles(cb_in, cb_in, in_off + c, in_off + c, 0);
    }
    tile_regs_commit();
    cb_reserve_back(cb_tmp1, 1);
    tile_regs_wait();
    pack_tile(0, cb_tmp1);
    tile_regs_release();
    cb_push_back(cb_tmp1, 1);

    // 2. inv_rms = rsqrt(row_sum(x2sum) * (1/128) + eps) -> cb_inv_rms
    cb_wait_front(cb_tmp1, 1);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp1, cb_scaler, cb_inv_rms);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp1, cb_scaler, 0, 0, 0);
    ct2_mad_rsqrt_tile_init();
    ct2_mad_rsqrt_col0(0, inv_hd_bits, eps_bits);
    tile_regs_commit();
    cb_reserve_back(cb_inv_rms, 1);
    tile_regs_wait();
    pack_tile(0, cb_inv_rms);
    tile_regs_release();
    cb_push_back(cb_inv_rms, 1);
    reduce_uninit(cb_tmp1);
    cb_pop_front(cb_tmp1, 1);

    // 3. tmp[c] = in[c] * bcast_col(inv_rms) -> cb_tmp
    cb_wait_front(cb_inv_rms, 1);
    mul_bcast_cols_init(cb_in, cb_inv_rms);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4u; ++c) {
        mul_tiles_bcast_cols(cb_in, cb_inv_rms, in_off + c, 0, c);
    }
    tile_regs_commit();
    cb_reserve_back(cb_tmp, 4);
    tile_regs_wait();
    for (uint32_t c = 0; c < 4u; ++c) {
        pack_tile(c, cb_tmp);
    }
    tile_regs_release();
    cb_push_back(cb_tmp, 4);
    cb_pop_front(cb_inv_rms, 1);

    // 4. norm[c] = tmp[c] * bcast_row(w[c]) -> cb_norm
    cb_wait_front(cb_tmp, 4);
    mul_bcast_rows_init(cb_tmp, cb_w);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4u; ++c) {
        mul_tiles_bcast_rows(cb_tmp, cb_w, c, c, c);
    }
    tile_regs_commit();
    cb_reserve_back(cb_norm, 4);
    tile_regs_wait();
    for (uint32_t c = 0; c < 4u; ++c) {
        pack_tile(c, cb_norm);
    }
    tile_regs_release();
    cb_push_back(cb_norm, 4);
    cb_pop_front(cb_tmp, 4);

    // 5. rot[c] = norm[c] @ tm -> cb_rot
    cb_wait_front(cb_norm, 4);
    matmul_init(cb_norm, cb_tm);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4u; ++c) {
        matmul_tiles(cb_norm, cb_tm, c, 0, c);
    }
    tile_regs_commit();
    cb_reserve_back(cb_rot, 4);
    tile_regs_wait();
    for (uint32_t c = 0; c < 4u; ++c) {
        pack_tile(c, cb_rot);
    }
    tile_regs_release();
    cb_push_back(cb_rot, 4);

    // 6. out[c] = norm[c] * cos[c] + rot[c] * sin[c] (accumulated directly in FP32 DST!), optional * scale
    cb_wait_front(cb_rot, 4);
    mul_init(cb_norm, cb_cos);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4u; ++c) {
        mul_tiles(cb_norm, cb_cos, c, c, c);
        mul_tiles(cb_rot, cb_sin, c, c, c);
    }
    if (apply_scale) {
        binop_with_scalar_tile_init();
        for (uint32_t c = 0; c < 4u; ++c) {
            mul_unary_tile(c, scale_bits);
        }
    }
    tile_regs_commit();
    cb_pop_front(cb_norm, 4);
    cb_pop_front(cb_rot, 4);

    cb_reserve_back(cb_out_bf16, 4);
    if (pack_bfp8) {
        cb_reserve_back(cb_out_bfp8, 4);
    }
    tile_regs_wait();
    for (uint32_t c = 0; c < 4u; ++c) {
        pack_tile(c, cb_out_bf16);
    }
    if (pack_bfp8) {
        pack_reconfig_data_format(cb_out_bfp8);
        for (uint32_t c = 0; c < 4u; ++c) {
            pack_tile(c, cb_out_bfp8);
        }
        pack_reconfig_data_format(cb_out_bf16);
    }
    tile_regs_release();
    cb_push_back(cb_out_bf16, 4);
    if (pack_bfp8) {
        cb_push_back(cb_out_bfp8, 4);
    }
}

void kernel_main() {
    constexpr uint32_t G           = get_compile_time_arg_val(0);
    constexpr uint32_t SCALE_BITS  = get_compile_time_arg_val(1);
    constexpr uint32_t INV_HD_BITS = get_compile_time_arg_val(2);
    constexpr uint32_t EPS_BITS    = get_compile_time_arg_val(3);

    constexpr uint32_t cb_k_in    = tt::CBIndex::c_0;
    constexpr uint32_t cb_v_in    = tt::CBIndex::c_1;
    constexpr uint32_t cb_sqn     = tt::CBIndex::c_2;
    constexpr uint32_t cb_skn     = tt::CBIndex::c_3;
    constexpr uint32_t cb_cos     = tt::CBIndex::c_4;
    constexpr uint32_t cb_sin     = tt::CBIndex::c_5;
    constexpr uint32_t cb_tm      = tt::CBIndex::c_6;
    constexpr uint32_t cb_q_in    = tt::CBIndex::c_7;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_8;
    constexpr uint32_t cb_mask    = tt::CBIndex::c_9;

    constexpr uint32_t cb_k_bfp8  = tt::CBIndex::c_16;
    constexpr uint32_t cb_v_bfp8  = tt::CBIndex::c_17;
    constexpr uint32_t cb_out     = tt::CBIndex::c_18;

    constexpr uint32_t cb_k_bf16  = tt::CBIndex::c_24;
    constexpr uint32_t cb_q_rot   = tt::CBIndex::c_25;
    constexpr uint32_t cb_tmp1    = tt::CBIndex::c_26;
    constexpr uint32_t cb_inv_rms = tt::CBIndex::c_27;
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_28;
    constexpr uint32_t cb_norm    = tt::CBIndex::c_29;
    constexpr uint32_t cb_rot     = tt::CBIndex::c_30;
    constexpr uint32_t cb_s       = tt::CBIndex::c_31;

    compute_kernel_hw_startup(cb_v_in, cb_v_in, cb_v_bfp8);

    // 1. Pack V -> BFP8 immediately so BRISC writes self_v_cache while we compute K & Q!
    cb_wait_front(cb_v_in, 4);
    copy_init(cb_v_in);
    tile_regs_acquire();
    for (uint32_t c = 0; c < 4u; ++c) {
        copy_tile(cb_v_in, c, c);
    }
    tile_regs_commit();
    cb_reserve_back(cb_v_bfp8, 4);
    tile_regs_wait();
    pack_reconfig_data_format(cb_v_bfp8);
    for (uint32_t c = 0; c < 4u; ++c) {
        pack_tile(c, cb_v_bfp8);
    }
    tile_regs_release();
    cb_push_back(cb_v_bfp8, 4);

    // 2. K RMSNorm + RoPE -> BOTH cb_k_bf16 (for SDPA) AND cb_k_bfp8 (for self_k_cache!)
    cb_wait_front(cb_k_in, 4);
    cb_wait_front(cb_skn, 4);
    cb_wait_front(cb_cos, 4);
    cb_wait_front(cb_sin, 4);
    cb_wait_front(cb_tm, 1);
    cb_wait_front(cb_scaler, 1);

    rmsnorm_rope_4tiles(
        cb_k_in, 0, cb_skn, cb_cos, cb_sin, cb_tm, cb_scaler,
        cb_tmp1, cb_inv_rms, cb_tmp, cb_norm, cb_rot,
        cb_k_bf16, cb_k_bfp8, true, false, INV_HD_BITS, EPS_BITS, SCALE_BITS);
    cb_pop_front(cb_k_in, 4);
    cb_pop_front(cb_skn, 4);

    // 3. For each query head g = 0..G-1: Q RMSNorm + RoPE + scale -> 1-tile causal SDPA -> cb_out!
    cb_wait_front(cb_sqn, 4);
    cb_wait_front(cb_q_in, G * 4u);
    cb_wait_front(cb_mask, 1);
    cb_wait_front(cb_k_bf16, 4);

    for (uint32_t g = 0; g < G; ++g) {
        rmsnorm_rope_4tiles(
            cb_q_in, g * 4u, cb_sqn, cb_cos, cb_sin, cb_tm, cb_scaler,
            cb_tmp1, cb_inv_rms, cb_tmp, cb_norm, cb_rot,
            cb_q_rot, cb_k_bfp8, false, true, INV_HD_BITS, EPS_BITS, SCALE_BITS);

        // 3a. S = Q_rot @ K_bf16^T (1 tile!) -> cb_tmp1
        cb_wait_front(cb_q_rot, 4);
        matmul_init(cb_q_rot, cb_k_bf16, /*transpose=*/1);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4u; ++c) {
            matmul_tiles(cb_q_rot, cb_k_bf16, c, c, 0);
        }
        tile_regs_commit();
        cb_pop_front(cb_q_rot, 4);
        cb_reserve_back(cb_tmp1, 1);
        tile_regs_wait();
        pack_tile(0, cb_tmp1);
        tile_regs_release();
        cb_push_back(cb_tmp1, 1);

        // 3b. S_masked = S + causal_mask -> cb_s
        cb_wait_front(cb_tmp1, 1);
        add_init(cb_tmp1, cb_mask);
        tile_regs_acquire();
        add_tiles(cb_tmp1, cb_mask, 0, 0, 0);
        tile_regs_commit();
        cb_pop_front(cb_tmp1, 1);
        cb_reserve_back(cb_s, 1);
        tile_regs_wait();
        pack_tile(0, cb_s);
        tile_regs_release();
        cb_push_back(cb_s, 1);

        // 3c. row_max = reduce_row<MAX>(S_masked) -> cb_inv_rms
        cb_wait_front(cb_s, 1);
        reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, cb_inv_rms);
        tile_regs_acquire();
        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, 0, 0, 0);
        tile_regs_commit();
        cb_reserve_back(cb_inv_rms, 1);
        tile_regs_wait();
        pack_tile(0, cb_inv_rms);
        tile_regs_release();
        cb_push_back(cb_inv_rms, 1);
        reduce_uninit(cb_s);

        // 3d. P = exp(S_masked - bcast_col(row_max)) -> cb_tmp1 (ReLU>=0, VectorMode::R covers rows 0..15!)
        cb_wait_front(cb_inv_rms, 1);
        sub_bcast_cols_init(cb_s, cb_inv_rms);
        exp_tile_init<true, 0x3F800000, InputClamping::None>();
        PACK((llk_pack_relu_config(ReluConfig::zero())));
        tile_regs_acquire();
        sub_tiles_bcast_cols(cb_s, cb_inv_rms, 0, 0, 0);
        exp_tile<true, false, InputClamping::None, 8>(0, VectorMode::R);
        tile_regs_commit();
        cb_pop_front(cb_s, 1);
        cb_pop_front(cb_inv_rms, 1);
        cb_reserve_back(cb_tmp1, 1);
        tile_regs_wait();
        pack_tile(0, cb_tmp1);
        tile_regs_release();
        PACK((llk_pack_relu_config(ReluConfig::none())));
        cb_push_back(cb_tmp1, 1);

        // 3e. inv_sum = recip(reduce_row<SUM>(P)) -> cb_inv_rms
        cb_wait_front(cb_tmp1, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp1, cb_scaler, cb_inv_rms);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp1, cb_scaler, 0, 0, 0);
        ct2_fast_recip_tile_init();
        ct2_fast_recip_col0(0);
        tile_regs_commit();
        cb_reserve_back(cb_inv_rms, 1);
        tile_regs_wait();
        pack_tile(0, cb_inv_rms);
        tile_regs_release();
        cb_push_back(cb_inv_rms, 1);
        reduce_uninit(cb_tmp1);

        // 3f. O_raw[0..3] = P @ V[0..3] -> cb_tmp
        matmul_init(cb_tmp1, cb_v_in, /*transpose=*/0);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4u; ++c) {
            matmul_tiles(cb_tmp1, cb_v_in, 0, c, c);
        }
        tile_regs_commit();
        cb_pop_front(cb_tmp1, 1);
        cb_reserve_back(cb_tmp, 4);
        tile_regs_wait();
        for (uint32_t c = 0; c < 4u; ++c) {
            pack_tile(c, cb_tmp);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, 4);

        // 3g. O[0..3] = O_raw[0..3] * bcast_col(inv_sum) -> cb_out
        cb_wait_front(cb_tmp, 4);
        cb_wait_front(cb_inv_rms, 1);
        mul_bcast_cols_init(cb_tmp, cb_inv_rms);
        tile_regs_acquire();
        for (uint32_t c = 0; c < 4u; ++c) {
            mul_tiles_bcast_cols(cb_tmp, cb_inv_rms, c, 0, c);
        }
        tile_regs_commit();
        cb_pop_front(cb_tmp, 4);
        cb_pop_front(cb_inv_rms, 1);
        cb_reserve_back(cb_out, 4);
        tile_regs_wait();
        for (uint32_t c = 0; c < 4u; ++c) {
            pack_tile(c, cb_out);
        }
        tile_regs_release();
        cb_push_back(cb_out, 4);
    }

    cb_pop_front(cb_k_bf16, 4);
    cb_pop_front(cb_v_in, 4);
    cb_pop_front(cb_q_in, G * 4u);
    cb_pop_front(cb_sqn, 4);
    cb_pop_front(cb_cos, 4);
    cb_pop_front(cb_sin, 4);
    cb_pop_front(cb_tm, 1);
    cb_pop_front(cb_scaler, 1);
    cb_pop_front(cb_mask, 1);
}
