// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for ct2_enc_cross_kv_norm_fill (supports BF16 and BFP8 input!):
// For each unit (4 tiles of ck and 4 tiles of cv):
//   - Applies FP32-DST RMSNorm with ckn to ck -> packs BFP4/BFP8 (cb_ck_bfp8) [and BF16 (cb_ck_bf16) if !SKIP_4D].
//   - Copies cv -> packs BFP4/BFP8 (cb_cv_bfp8) [and BF16 (cb_cv_bf16) if !SKIP_4D].

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"

#ifdef TRISC_MATH
#include "sfpu/ckernel_sfpu_converter.h"
namespace ckernel::sfpu {
inline void ct2_add_rsqrt_init() {
    sfpi::vConstIntPrgm0 = 0x5f0b3892;
    sfpi::vConstFloatPrgm1 = 1.89099014875f;
}

template <int ITERATIONS = 8>
inline void calculate_ct2_add_rsqrt(uint32_t eps_bits) {
    sfpi::vFloat eps = Converter::as_float(eps_bits);
    sfpi::vFloat half = 0.5f;
    sfpi::vFloat three_half = 1.5f;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0] + eps;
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

FORCE_INLINE void ct2_add_rsqrt_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::rsqrt>(sfpu::ct2_add_rsqrt_init));
}

FORCE_INLINE void ct2_add_rsqrt_col0(uint32_t idst, uint32_t eps_bits) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_add_rsqrt, (8), idst, VectorMode::C, eps_bits));
}

void kernel_main() {
    constexpr uint32_t SKIP_4D  = get_compile_time_arg_val(0);
    constexpr uint32_t EPS_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t IN_BFP8  = get_compile_time_arg_val(2);
    const uint32_t num_units    = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_ck_in   = tt::CBIndex::c_0;
    constexpr uint32_t cb_cv_in   = tt::CBIndex::c_1;
    constexpr uint32_t cb_ckn     = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_3;

    constexpr uint32_t cb_ck_bf16 = tt::CBIndex::c_16;  // Float16_b (only if !SKIP_4D)
    constexpr uint32_t cb_cv_bf16 = tt::CBIndex::c_17;  // Float16_b (only if !SKIP_4D)
    constexpr uint32_t cb_ck_bfp8 = tt::CBIndex::c_18;  // Bfp8_b or Bfp4_b
    constexpr uint32_t cb_cv_bfp8 = tt::CBIndex::c_19;  // Bfp8_b or Bfp4_b

    constexpr uint32_t cb_x2sum   = tt::CBIndex::c_24;
    constexpr uint32_t cb_inv_rms = tt::CBIndex::c_26;
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_27;

    compute_kernel_hw_startup(cb_ck_in, cb_ck_in, cb_x2sum);
    ct2_add_rsqrt_tile_init();

    cb_wait_front(cb_ckn, 4);
    cb_wait_front(cb_scaler, 1);

    for (uint32_t u = 0; u < num_units; ++u) {
        // ---- K: RMSNorm -> BFP4/BFP8 (+ optional BF16) ----
        cb_wait_front(cb_ck_in, 4);
        pack_reconfig_data_format(cb_x2sum);
        if constexpr (IN_BFP8 != 0u) {
            reconfig_data_format(cb_ck_in, cb_ck_in);
        }

        mul_init(cb_ck_in, cb_ck_in);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles(cb_ck_in, cb_ck_in, k, k, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_x2sum, 1);
        tile_regs_wait();
        pack_tile(0, cb_x2sum);
        tile_regs_release();
        cb_push_back(cb_x2sum, 1);

        // Fused row_sum * (1/128) + eps + rsqrt in ONE DST pass! (cb_scaler already holds 1/128)
        cb_wait_front(cb_x2sum, 1);
        if constexpr (IN_BFP8 != 0u) {
            reconfig_data_format(cb_x2sum, cb_scaler);
        }
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, cb_inv_rms);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, 0, 0, 0);
        ct2_add_rsqrt_col0(0, EPS_BITS);
        tile_regs_commit();
        cb_reserve_back(cb_inv_rms, 1);
        tile_regs_wait();
        pack_tile(0, cb_inv_rms);
        tile_regs_release();
        cb_push_back(cb_inv_rms, 1);
        reduce_uninit(cb_x2sum);
        cb_pop_front(cb_x2sum, 1);

        cb_wait_front(cb_inv_rms, 1);
        if constexpr (IN_BFP8 != 0u) {
            reconfig_data_format(cb_ck_in, cb_inv_rms);
        }
        mul_bcast_cols_init(cb_ck_in, cb_inv_rms);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles_bcast_cols(cb_ck_in, cb_inv_rms, k, 0, k);
        }
        tile_regs_commit();
        cb_reserve_back(cb_tmp, 4);
        tile_regs_wait();
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_tmp);
        }
        tile_regs_release();
        cb_push_back(cb_tmp, 4);
        cb_pop_front(cb_inv_rms, 1);
        cb_pop_front(cb_ck_in, 4);

        cb_wait_front(cb_tmp, 4);
        if constexpr (IN_BFP8 != 0u) {
            reconfig_data_format(cb_tmp, cb_ckn);
        }
        mul_bcast_rows_init(cb_tmp, cb_ckn);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            mul_tiles_bcast_rows(cb_tmp, cb_ckn, k, k, k);
        }
        tile_regs_commit();
        cb_pop_front(cb_tmp, 4);

        if constexpr (SKIP_4D == 0u) {
            cb_reserve_back(cb_ck_bf16, 4);
        }
        cb_reserve_back(cb_ck_bfp8, 4);
        tile_regs_wait();
        if constexpr (SKIP_4D == 0u) {
            pack_reconfig_data_format(cb_ck_bf16);
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile(k, cb_ck_bf16);
            }
        }
        pack_reconfig_data_format(cb_ck_bfp8);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_ck_bfp8);
        }
        tile_regs_release();
        if constexpr (SKIP_4D == 0u) {
            cb_push_back(cb_ck_bf16, 4);
        }
        cb_push_back(cb_ck_bfp8, 4);

        // ---- V: Copy -> BFP4/BFP8 (+ optional BF16) ----
        cb_wait_front(cb_cv_in, 4);
        if constexpr (IN_BFP8 != 0u) {
            reconfig_data_format_srca(cb_cv_in);
        }
        copy_init(cb_cv_in);
        tile_regs_acquire();
        for (uint32_t k = 0; k < 4; ++k) {
            copy_tile(cb_cv_in, k, k);
        }
        tile_regs_commit();
        cb_pop_front(cb_cv_in, 4);

        if constexpr (SKIP_4D == 0u) {
            cb_reserve_back(cb_cv_bf16, 4);
        }
        cb_reserve_back(cb_cv_bfp8, 4);
        tile_regs_wait();
        if constexpr (SKIP_4D == 0u) {
            pack_reconfig_data_format(cb_cv_bf16);
            for (uint32_t k = 0; k < 4; ++k) {
                pack_tile(k, cb_cv_bf16);
            }
        }
        pack_reconfig_data_format(cb_cv_bfp8);
        for (uint32_t k = 0; k < 4; ++k) {
            pack_tile(k, cb_cv_bfp8);
        }
        tile_regs_release();
        if constexpr (SKIP_4D == 0u) {
            cb_push_back(cb_cv_bf16, 4);
        }
        cb_push_back(cb_cv_bfp8, 4);
    }

    cb_pop_front(cb_ckn, 4);
    cb_pop_front(cb_scaler, 1);
}
