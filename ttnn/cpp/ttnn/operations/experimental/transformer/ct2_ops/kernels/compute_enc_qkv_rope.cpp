// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for ct2_enc_qkv_qknorm_rope (unit order u = tt * BH + bh):
// Batches 2 units (Q0, K0, Q1, K1 = 4 head-strips = 12 tiles) across all RMSNorm + RoPE phases,
// cutting hardware reconfig/init stalls 4x while preserving exact FP32-DST RMSNorm!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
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
}  // namespace ckernel::sfpu
#endif

FORCE_INLINE void ct2_mad_rsqrt_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::ct2_mad_rsqrt_init));
}

FORCE_INLINE void ct2_mad_rsqrt_col0(uint32_t idst, uint32_t inv_d_bits, uint32_t eps_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_mad_rsqrt, (8), idst, VectorMode::C, inv_d_bits, eps_bits));
}

void kernel_main() {
    constexpr uint32_t BH          = get_compile_time_arg_val(0);
    constexpr uint32_t INV_HD_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS    = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_BFP8    = get_compile_time_arg_val(3);
    constexpr uint32_t SKIP_V      = get_compile_time_arg_val(4);
    constexpr uint32_t QKV_IS_BFP8 = get_compile_time_arg_val(5);
    constexpr uint32_t PRECOMPUTED_CS = get_compile_time_arg_val(6);
    const uint32_t start_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units  = get_arg_val<uint32_t>(1);

    if (num_units == 0) {
        return;
    }

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;   // 12 tiles
    constexpr uint32_t cb_k_in    = tt::CBIndex::c_1;   // 12 tiles
    constexpr uint32_t cb_qn      = tt::CBIndex::c_2;   // 3 tiles
    constexpr uint32_t cb_kn      = tt::CBIndex::c_3;   // 3 tiles
    constexpr uint32_t cb_cos     = tt::CBIndex::c_4;   // max_n_tt * 3 tiles
    constexpr uint32_t cb_sin     = tt::CBIndex::c_5;   // max_n_tt * 3 tiles
    constexpr uint32_t cb_tm      = tt::CBIndex::c_6;   // 1 tile
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_7;   // 1 tile
    constexpr uint32_t cb_v_in    = tt::CBIndex::c_8;   // 6 tiles (if !SKIP_V && OUT_BFP8)

    constexpr uint32_t cb_q_out   = tt::CBIndex::c_16;  // 12 tiles
    constexpr uint32_t cb_k_out   = tt::CBIndex::c_17;  // 12 tiles
    constexpr uint32_t cb_v_out   = tt::CBIndex::c_18;  // 6 tiles

    constexpr uint32_t cb_x2sum   = tt::CBIndex::c_24;  // 4 tiles: [Q0, Q1, K0, K1]
    constexpr uint32_t cb_sin_q   = tt::CBIndex::c_25;  // max_n_tt * 3 tiles: sin * qn_swap
    constexpr uint32_t cb_inv_rms = tt::CBIndex::c_26;  // 4 tiles: [Q0, Q1, K0, K1]
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_27;  // 12 tiles: [Q0(3), Q1(3), K0(3), K1(3)]
    constexpr uint32_t cb_cos_q   = tt::CBIndex::c_28;  // max_n_tt * 3 tiles: cos * qn
    constexpr uint32_t cb_rot     = tt::CBIndex::c_29;  // 12 tiles: [Q0(3), Q1(3), K0(3), K1(3)]
    constexpr uint32_t cb_cos_k   = tt::CBIndex::c_30;  // max_n_tt * 3 tiles: cos * kn
    constexpr uint32_t cb_sin_k   = tt::CBIndex::c_31;  // max_n_tt * 3 tiles: sin * kn_swap

    const uint32_t tt_min = start_unit / BH;
    const uint32_t tt_max = (start_unit + num_units - 1) / BH;
    const uint32_t cs_tiles = (tt_max - tt_min + 1) * 3;

    if constexpr (PRECOMPUTED_CS != 0u) {
        compute_kernel_hw_startup(cb_cos_q, cb_cos_q, cb_x2sum);
        ct2_mad_rsqrt_tile_init();
        cb_wait_front(cb_tm, 1);
        cb_wait_front(cb_scaler, 1);
        cb_wait_front(cb_cos_q, cs_tiles);
        cb_wait_front(cb_sin_q, cs_tiles);
        cb_wait_front(cb_cos_k, cs_tiles);
        cb_wait_front(cb_sin_k, cs_tiles);
    } else {
        compute_kernel_hw_startup(cb_cos, cb_qn, cb_cos_q);
        ct2_mad_rsqrt_tile_init();

        cb_wait_front(cb_qn, 6);
        cb_wait_front(cb_kn, 6);
        cb_wait_front(cb_tm, 1);
        cb_wait_front(cb_cos, cs_tiles);
        cb_wait_front(cb_sin, cs_tiles);
        cb_wait_front(cb_scaler, 1);

        // Precompute cos_q = cos * qn, sin_q = sin * qn_swap, cos_k = cos * kn, sin_k = sin * kn_swap ONCE!
        // Algebraically eliminates the entire per-unit QK-norm weight multiply (Step 4) for all units!
        mul_bcast_rows_init(cb_cos, cb_qn);
        cb_reserve_back(cb_cos_q, cs_tiles);
        cb_reserve_back(cb_sin_q, cs_tiles);
        cb_reserve_back(cb_cos_k, cs_tiles);
        cb_reserve_back(cb_sin_k, cs_tiles);
        for (uint32_t t = 0; t < cs_tiles; t += 3u) {
            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_cos, cb_qn, t + 0u, 0u, 0);
            mul_tiles_bcast_rows(cb_cos, cb_qn, t + 1u, 1u, 1);
            mul_tiles_bcast_rows(cb_cos, cb_qn, t + 2u, 2u, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_cos_q);
            pack_tile(1, cb_cos_q);
            pack_tile(2, cb_cos_q);
            tile_regs_release();

            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_sin, cb_qn, t + 0u, 3u, 0);
            mul_tiles_bcast_rows(cb_sin, cb_qn, t + 1u, 4u, 1);
            mul_tiles_bcast_rows(cb_sin, cb_qn, t + 2u, 5u, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sin_q);
            pack_tile(1, cb_sin_q);
            pack_tile(2, cb_sin_q);
            tile_regs_release();

            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_cos, cb_kn, t + 0u, 0u, 0);
            mul_tiles_bcast_rows(cb_cos, cb_kn, t + 1u, 1u, 1);
            mul_tiles_bcast_rows(cb_cos, cb_kn, t + 2u, 2u, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_cos_k);
            pack_tile(1, cb_cos_k);
            pack_tile(2, cb_cos_k);
            tile_regs_release();

            tile_regs_acquire();
            mul_tiles_bcast_rows(cb_sin, cb_kn, t + 0u, 3u, 0);
            mul_tiles_bcast_rows(cb_sin, cb_kn, t + 1u, 4u, 1);
            mul_tiles_bcast_rows(cb_sin, cb_kn, t + 2u, 5u, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_sin_k);
            pack_tile(1, cb_sin_k);
            pack_tile(2, cb_sin_k);
            tile_regs_release();
        }
        cb_push_back(cb_cos_q, cs_tiles);
        cb_push_back(cb_sin_q, cs_tiles);
        cb_push_back(cb_cos_k, cs_tiles);
        cb_push_back(cb_sin_k, cs_tiles);
        cb_pop_front(cb_qn, 6);
        cb_pop_front(cb_kn, 6);
        cb_pop_front(cb_cos, cs_tiles);
        cb_pop_front(cb_sin, cs_tiles);
        cb_wait_front(cb_cos_q, cs_tiles);
        cb_wait_front(cb_sin_q, cs_tiles);
        cb_wait_front(cb_cos_k, cs_tiles);
        cb_wait_front(cb_sin_k, cs_tiles);
    }

    for (uint32_t i = 0; i < num_units; i += 2u) {
        const uint32_t grp = (i + 2u <= num_units) ? 2u : 1u;
        const uint32_t grp3 = grp * 3u;
        const uint32_t cs0 = ((start_unit + i) / BH - tt_min) * 3u;
        const uint32_t cs1 = (grp == 2u) ? (((start_unit + i + 1u) / BH - tt_min) * 3u) : cs0;
        const uint32_t cs_arr[2] = {cs0, cs1};

        if constexpr (OUT_BFP8 != 0 && SKIP_V == 0) {
            cb_wait_front(cb_v_in, grp3);
            copy_init(cb_v_in);
            pack_reconfig_data_format(cb_v_out);
            for (uint32_t g = 0; g < grp; ++g) {
                tile_regs_acquire();
                copy_tile(cb_v_in, g * 3u + 0u, 0);
                copy_tile(cb_v_in, g * 3u + 1u, 1);
                copy_tile(cb_v_in, g * 3u + 2u, 2);
                tile_regs_commit();
                cb_reserve_back(cb_v_out, 3);
                tile_regs_wait();
                pack_tile(0, cb_v_out);
                pack_tile(1, cb_v_out);
                pack_tile(2, cb_v_out);
                tile_regs_release();
                cb_push_back(cb_v_out, 3);
            }
            pack_reconfig_data_format(cb_x2sum);
            cb_pop_front(cb_v_in, grp3);
        }

        cb_wait_front(cb_q_in, grp3);
        cb_wait_front(cb_k_in, grp3);

        // 1. x2sum for Q0, Q1, K0, K1 in ONE DST acquire!
        if constexpr (QKV_IS_BFP8 != 0) {
            reconfig_data_format(cb_q_in, cb_q_in);
        }
        mul_init(cb_q_in, cb_q_in);
        tile_regs_acquire();
        for (uint32_t g = 0; g < grp; ++g) {
            const uint32_t o = g * 3u;
            mul_tiles(cb_q_in, cb_q_in, o + 0u, o + 0u, g);
            mul_tiles(cb_q_in, cb_q_in, o + 1u, o + 1u, g);
            mul_tiles(cb_q_in, cb_q_in, o + 2u, o + 2u, g);
            mul_tiles(cb_k_in, cb_k_in, o + 0u, o + 0u, 2u + g);
            mul_tiles(cb_k_in, cb_k_in, o + 1u, o + 1u, 2u + g);
            mul_tiles(cb_k_in, cb_k_in, o + 2u, o + 2u, 2u + g);
        }
        tile_regs_commit();
        cb_reserve_back(cb_x2sum, 4);
        tile_regs_wait();
        for (uint32_t g = 0; g < grp; ++g) {
            pack_tile<true>(g, cb_x2sum, g);
            pack_tile<true>(2u + g, cb_x2sum, 2u + g);
        }
        tile_regs_release();
        cb_push_back(cb_x2sum, 4);

        // 2. inv_rms for Q0, Q1, K0, K1 in ONE DST acquire!
        cb_wait_front(cb_x2sum, 4);
        if constexpr (QKV_IS_BFP8 != 0) {
            reconfig_data_format(cb_x2sum, cb_scaler);
        }
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, cb_inv_rms);
        tile_regs_acquire();
        for (uint32_t g = 0; g < grp; ++g) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, g, 0, g);
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, 2u + g, 0, 2u + g);
        }
        for (uint32_t g = 0; g < grp; ++g) {
            ct2_mad_rsqrt_col0(g, INV_HD_BITS, EPS_BITS);
            ct2_mad_rsqrt_col0(2u + g, INV_HD_BITS, EPS_BITS);
        }
        tile_regs_commit();
        cb_reserve_back(cb_inv_rms, 4);
        tile_regs_wait();
        for (uint32_t g = 0; g < grp; ++g) {
            pack_tile<true>(g, cb_inv_rms, g);
            pack_tile<true>(2u + g, cb_inv_rms, 2u + g);
        }
        tile_regs_release();
        cb_push_back(cb_inv_rms, 4);
        reduce_uninit(cb_x2sum);
        cb_pop_front(cb_x2sum, 4);

        // 3. tmp = in * bcast_col(inv_rms) for Q0, Q1, K0, K1 (ONE mul_bcast_cols_init!)
        cb_wait_front(cb_inv_rms, 4);
        cb_reserve_back(cb_tmp, 12);
        if constexpr (QKV_IS_BFP8 != 0) {
            reconfig_data_format(cb_q_in, cb_inv_rms);
        }
        mul_bcast_cols_init(cb_q_in, cb_inv_rms);
        for (uint32_t g = 0; g < grp; ++g) {
            const uint32_t o = g * 3u;
            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_q_in, cb_inv_rms, o + 0u, g, 0);
            mul_tiles_bcast_cols(cb_q_in, cb_inv_rms, o + 1u, g, 1);
            mul_tiles_bcast_cols(cb_q_in, cb_inv_rms, o + 2u, g, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_tmp, o + 0u);
            pack_tile<true>(1, cb_tmp, o + 1u);
            pack_tile<true>(2, cb_tmp, o + 2u);
            tile_regs_release();

            tile_regs_acquire();
            mul_tiles_bcast_cols(cb_k_in, cb_inv_rms, o + 0u, 2u + g, 0);
            mul_tiles_bcast_cols(cb_k_in, cb_inv_rms, o + 1u, 2u + g, 1);
            mul_tiles_bcast_cols(cb_k_in, cb_inv_rms, o + 2u, 2u + g, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_tmp, 6u + o + 0u);
            pack_tile<true>(1, cb_tmp, 6u + o + 1u);
            pack_tile<true>(2, cb_tmp, 6u + o + 2u);
            tile_regs_release();
        }
        cb_push_back(cb_tmp, 12);
        cb_pop_front(cb_inv_rms, 4);
        cb_pop_front(cb_q_in, grp3);
        cb_pop_front(cb_k_in, grp3);

        // 4. rot = tmp @ tm (Step 4 QK-norm weight multiply eliminated via precomputed cos_q/sin_q/cos_k/sin_k!)
        cb_wait_front(cb_tmp, 12);
        cb_reserve_back(cb_rot, 12);
        if constexpr (QKV_IS_BFP8 != 0) {
            reconfig_data_format(cb_tmp, cb_tm);
        }
        matmul_init(cb_tmp, cb_tm);
        for (uint32_t g = 0; g < grp; ++g) {
            const uint32_t o = g * 3u;
            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_tm, o + 0u, 0, 0);
            matmul_tiles(cb_tmp, cb_tm, o + 1u, 0, 1);
            matmul_tiles(cb_tmp, cb_tm, o + 2u, 0, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_rot, o + 0u);
            pack_tile<true>(1, cb_rot, o + 1u);
            pack_tile<true>(2, cb_rot, o + 2u);
            tile_regs_release();

            tile_regs_acquire();
            matmul_tiles(cb_tmp, cb_tm, 6u + o + 0u, 0, 0);
            matmul_tiles(cb_tmp, cb_tm, 6u + o + 1u, 0, 1);
            matmul_tiles(cb_tmp, cb_tm, 6u + o + 2u, 0, 2);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_rot, 6u + o + 0u);
            pack_tile<true>(1, cb_rot, 6u + o + 1u);
            pack_tile<true>(2, cb_rot, 6u + o + 2u);
            tile_regs_release();
        }
        cb_push_back(cb_rot, 12);

        // 5. out_q = tmp * cos_q + rot * sin_q, out_k = tmp * cos_k + rot * sin_k
        cb_wait_front(cb_rot, 12);
        mul_init(cb_tmp, cb_cos_q);
        if constexpr (OUT_BFP8 != 0) {
            pack_reconfig_data_format(cb_q_out);
        }
        for (uint32_t g = 0; g < grp; ++g) {
            const uint32_t o = g * 3u;
            const uint32_t cso = cs_arr[g];
            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_cos_q, o + 0u, cso + 0u, 0);
            mul_tiles(cb_tmp, cb_cos_q, o + 1u, cso + 1u, 1);
            mul_tiles(cb_tmp, cb_cos_q, o + 2u, cso + 2u, 2);
            mul_tiles(cb_rot, cb_sin_q, o + 0u, cso + 0u, 0);
            mul_tiles(cb_rot, cb_sin_q, o + 1u, cso + 1u, 1);
            mul_tiles(cb_rot, cb_sin_q, o + 2u, cso + 2u, 2);
            tile_regs_commit();
            cb_reserve_back(cb_q_out, 3);
            tile_regs_wait();
            pack_tile(0, cb_q_out);
            pack_tile(1, cb_q_out);
            pack_tile(2, cb_q_out);
            tile_regs_release();
            cb_push_back(cb_q_out, 3);

            tile_regs_acquire();
            mul_tiles(cb_tmp, cb_cos_k, 6u + o + 0u, cso + 0u, 0);
            mul_tiles(cb_tmp, cb_cos_k, 6u + o + 1u, cso + 1u, 1);
            mul_tiles(cb_tmp, cb_cos_k, 6u + o + 2u, cso + 2u, 2);
            mul_tiles(cb_rot, cb_sin_k, 6u + o + 0u, cso + 0u, 0);
            mul_tiles(cb_rot, cb_sin_k, 6u + o + 1u, cso + 1u, 1);
            mul_tiles(cb_rot, cb_sin_k, 6u + o + 2u, cso + 2u, 2);
            tile_regs_commit();
            cb_reserve_back(cb_k_out, 3);
            tile_regs_wait();
            pack_tile(0, cb_k_out);
            pack_tile(1, cb_k_out);
            pack_tile(2, cb_k_out);
            tile_regs_release();
            cb_push_back(cb_k_out, 3);
        }
        if constexpr (OUT_BFP8 != 0) {
            pack_reconfig_data_format(cb_x2sum);
        }
        cb_pop_front(cb_tmp, 12);
        cb_pop_front(cb_rot, 12);
    }

    cb_pop_front(cb_cos_q, cs_tiles);
    cb_pop_front(cb_sin_q, cs_tiles);
    cb_pop_front(cb_cos_k, cs_tiles);
    cb_pop_front(cb_sin_k, cs_tiles);
    cb_pop_front(cb_tm, 1);
    cb_pop_front(cb_scaler, 1);
}
