// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Ultra-fast fused decoder QKV compute + direct BFP4/BFP8 packing for K & V cache update (SEQS_PER_CORE >= 1):
// - Skips dead (pos < 0) slots via synchronized UNPACK->MATH/PACK alive_mask broadcast!
// - Supports PRECOMPUTED_CS=1 (cos_q=cos*sqn, sin_q=sin*sqn_swap, cos_k=cos*skn, sin_k=sin*skn_swap),
//   algebraically eliminating Step 4 (cb_norm = tmp * w -> -64 packs, -64 unpacks, -16 DST syncs/core)!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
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
    constexpr uint32_t INV_HD_BITS    = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS       = get_compile_time_arg_val(1);
    constexpr uint32_t SEQS_PER_CORE  = get_compile_time_arg_val(2);
    constexpr uint32_t PRECOMPUTED_CS = get_compile_time_arg_val(3);

    constexpr uint32_t cb_q_in    = tt::CBIndex::c_0;
    constexpr uint32_t cb_k_in    = tt::CBIndex::c_1;
    constexpr uint32_t cb_qn      = tt::CBIndex::c_2;  // cb_cos_k when PRECOMPUTED_CS==1
    constexpr uint32_t cb_kn      = tt::CBIndex::c_3;  // cb_sin_k when PRECOMPUTED_CS==1
    constexpr uint32_t cb_cos     = tt::CBIndex::c_4;  // cb_cos_q when PRECOMPUTED_CS==1
    constexpr uint32_t cb_sin     = tt::CBIndex::c_5;  // cb_sin_q when PRECOMPUTED_CS==1
    constexpr uint32_t cb_tm      = tt::CBIndex::c_6;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_7;
    constexpr uint32_t cb_v_in    = tt::CBIndex::c_8;
    constexpr uint32_t cb_alive   = tt::CBIndex::c_11;

    constexpr uint32_t cb_out_q   = tt::CBIndex::c_16;  // Float16_b sharded output Q (SEQS_PER_CORE * 4 tiles)
    constexpr uint32_t cb_k_bfp8  = tt::CBIndex::c_17;  // Bfp4_b / Bfp8_b -> BRISC self_k update
    constexpr uint32_t cb_v_bfp8  = tt::CBIndex::c_18;  // Bfp4_b / Bfp8_b -> BRISC self_v update

    constexpr uint32_t cb_x2sum   = tt::CBIndex::c_24;  // 2 tiles: [K, Q]
    constexpr uint32_t cb_inv_rms = tt::CBIndex::c_26;  // 2 tiles: [K, Q]
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_27;  // 8 tiles: [K(0..3), Q(4..7)]
    constexpr uint32_t cb_norm    = tt::CBIndex::c_28;  // 8 tiles (unused when PRECOMPUTED_CS==1)
    constexpr uint32_t cb_rot     = tt::CBIndex::c_29;  // 8 tiles: [K(0..3), Q(4..7)]

    compute_kernel_hw_startup(cb_v_in, cb_v_in, cb_v_bfp8);
    ct2_mad_rsqrt_tile_init();

    cb_wait_front(cb_scaler, 1);

    // Synchronize alive_mask across UNPACK, MATH, and PACK via built-in read_tile_value!
    cb_wait_front(cb_alive, 1);
    const uint32_t alive_mask = read_tile_value(cb_alive, 0, 0);
    cb_pop_front(cb_alive, 1);

    cb_wait_front(cb_tm, 1);
    if constexpr (PRECOMPUTED_CS == 0u) {
        cb_wait_front(cb_kn, 4);
        cb_wait_front(cb_qn, 4);
    }

    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        if (!(alive_mask & (1u << s))) {
            cb_reserve_back(cb_out_q, 4);
            cb_push_back(cb_out_q, 4);
            continue;
        }

        // 0. Pack V (4 tiles BF16 -> Bfp4_b/Bfp8_b) IMMEDIATELY so BRISC writes self_v while we compute K & Q!
        cb_wait_front(cb_v_in, 4);
        copy_init(cb_v_in);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            copy_tile(cb_v_in, k, k);
        }
        tile_regs_commit();
        cb_pop_front(cb_v_in, 4);
        cb_reserve_back(cb_v_bfp8, 4);
        tile_regs_wait();
        pack_reconfig_data_format(cb_v_bfp8);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_v_bfp8);
        }
        tile_regs_release();
        cb_push_back(cb_v_bfp8, 4);

        cb_wait_front(cb_k_in, 4);
        cb_wait_front(cb_q_in, 4);

        // 1. Batched K + Q x2sum in ONE DST acquire (dst[0]=K, dst[1]=Q)!
        pack_reconfig_data_format(cb_x2sum);
        mul_init(cb_k_in, cb_k_in);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles(cb_k_in, cb_k_in, k, k, 0);
            mul_tiles(cb_q_in, cb_q_in, k, k, 1);
        }
        tile_regs_commit();
        cb_reserve_back(cb_x2sum, 2);
        tile_regs_wait();
        pack_tile(0, cb_x2sum);
        pack_tile(1, cb_x2sum);
        tile_regs_release();
        cb_push_back(cb_x2sum, 2);

        // 2. Batched K + Q inv_rms in ONE DST acquire!
        cb_wait_front(cb_x2sum, 2);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, cb_inv_rms);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, 0, 0, 0);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, 1, 0, 1);
        ct2_mad_rsqrt_col0(0, INV_HD_BITS, EPS_BITS);
        ct2_mad_rsqrt_col0(1, INV_HD_BITS, EPS_BITS);
        tile_regs_commit();
        cb_reserve_back(cb_inv_rms, 2);
        tile_regs_wait();
        pack_tile(0, cb_inv_rms);
        pack_tile(1, cb_inv_rms);
        tile_regs_release();
        cb_push_back(cb_inv_rms, 2);
        reduce_uninit(cb_x2sum);
        cb_pop_front(cb_x2sum, 2);

        // 3. Batched K + Q tmp = in * bcast_col(inv_rms)
        cb_wait_front(cb_inv_rms, 2);
        cb_reserve_back(cb_tmp, 8);
        mul_bcast_cols_init(cb_k_in, cb_inv_rms);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles_bcast_cols(cb_k_in, cb_inv_rms, k, 0, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile<true>(k, cb_tmp, k);
        }
        tile_regs_release();

        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles_bcast_cols(cb_q_in, cb_inv_rms, k, 1, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile<true>(k, cb_tmp, 4u + k);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, 8);
        cb_pop_front(cb_inv_rms, 2);
        cb_pop_front(cb_k_in, 4);
        cb_pop_front(cb_q_in, 4);

        constexpr uint32_t cb_src_rope = (PRECOMPUTED_CS != 0u) ? cb_tmp : cb_norm;

        if constexpr (PRECOMPUTED_CS == 0u) {
            // 4. Batched K + Q norm = tmp * bcast_row(w) (ELIMINATED when PRECOMPUTED_CS==1!)
            cb_wait_front(cb_tmp, 8);
            cb_reserve_back(cb_norm, 8);
            mul_bcast_rows_init(cb_tmp, cb_kn);
            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                mul_tiles_bcast_rows(cb_tmp, cb_kn, k, k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile<true>(k, cb_norm, k);
            }
            tile_regs_release();

            tile_regs_acquire();
            for (uint32_t k = 0; k < 4; ++k) {
                mul_tiles_bcast_rows(cb_tmp, cb_qn, 4u + k, k, k);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile<true>(k, cb_norm, 4u + k);
            }
            tile_regs_release();
            cb_push_back(cb_norm, 8);
            cb_pop_front(cb_tmp, 8);
        }

        // 5. Batched K + Q rot = src @ tm_one (ONE matmul_init!)
        cb_wait_front(cb_src_rope, 8);
        cb_reserve_back(cb_rot, 8);
        matmul_init(cb_src_rope, cb_tm);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            matmul_tiles(cb_src_rope, cb_tm, k, 0, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile<true>(k, cb_rot, k);
        }
        tile_regs_release();

        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            matmul_tiles(cb_src_rope, cb_tm, 4u + k, 0, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile<true>(k, cb_rot, 4u + k);
        }
        tile_regs_release();
        cb_push_back(cb_rot, 8);

        // 6. Fused RoPE: out = src * cos + rot * sin in ONE mul_init + 2 DST acquires!
        cb_wait_front(cb_rot, 8);
        cb_wait_front(cb_cos, 4);
        cb_wait_front(cb_sin, 4);
        constexpr uint32_t cb_k_cos = (PRECOMPUTED_CS != 0u) ? cb_qn : cb_cos;
        constexpr uint32_t cb_k_sin = (PRECOMPUTED_CS != 0u) ? cb_kn : cb_sin;
        if constexpr (PRECOMPUTED_CS != 0u) {
            cb_wait_front(cb_k_cos, 4);
            cb_wait_front(cb_k_sin, 4);
        }
        mul_init(cb_src_rope, cb_k_cos);

        // K -> Bfp4_b/Bfp8_b cb_k_bfp8
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles(cb_src_rope, cb_k_cos, k, k, k);
            mul_tiles(cb_rot, cb_k_sin, k, k, k);
        }
        tile_regs_commit();
        cb_reserve_back(cb_k_bfp8, 4);
        tile_regs_wait();
        pack_reconfig_data_format(cb_k_bfp8);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_k_bfp8);
        }
        tile_regs_release();
        cb_push_back(cb_k_bfp8, 4);

        // Q -> BF16 sharded cb_out_q
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles(cb_src_rope, cb_cos, 4u + k, k, k);
            mul_tiles(cb_rot, cb_sin, 4u + k, k, k);
        }
        tile_regs_commit();
        cb_reserve_back(cb_out_q, 4);
        tile_regs_wait();
        pack_reconfig_data_format(cb_out_q);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_out_q);
        }
        tile_regs_release();
        cb_push_back(cb_out_q, 4);

        cb_pop_front(cb_src_rope, 8);
        cb_pop_front(cb_rot, 8);
        cb_pop_front(cb_cos, 4);
        cb_pop_front(cb_sin, 4);
        if constexpr (PRECOMPUTED_CS != 0u) {
            cb_pop_front(cb_k_cos, 4);
            cb_pop_front(cb_k_sin, 4);
        }
    }

    if constexpr (PRECOMPUTED_CS == 0u) {
        cb_pop_front(cb_kn, 4);
        cb_pop_front(cb_qn, 4);
    }
    cb_pop_front(cb_tm, 1);
    cb_pop_front(cb_scaler, 1);
}
