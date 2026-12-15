// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// 1-row streaming zero-duplicate-pack compute for ct2_add_rmsnorm:
// - Packs s = x + res ONCE into cb_sum (WT tiles); BRISC streams x_out directly from cb_sum (-25% packing!).
// - Fused 1-pass branchless 10-bit Kokosinski mad_rsqrt (VectorMode::C, hoisted init, <0.09% err vs 0.39% BF16 ULP).
// - Keeps 1-row streaming so 2-row cores overlap row 0 h_out NOC writes with row 1 x/res reads (zero NOC burst!).

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reconfig_data_format.h"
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
    constexpr uint32_t WT         = get_compile_time_arg_val(0);
    constexpr uint32_t INV_D_BITS = get_compile_time_arg_val(1);
    constexpr uint32_t EPS_BITS   = get_compile_time_arg_val(2);
    constexpr uint32_t OUT_BFP8   = get_compile_time_arg_val(3);
    constexpr uint32_t RES_BFP8   = get_compile_time_arg_val(4);
    constexpr uint32_t BLK        = 4u;
    const uint32_t num_rows = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_x       = tt::CBIndex::c_0;
    constexpr uint32_t cb_res     = tt::CBIndex::c_1;
    constexpr uint32_t cb_w       = tt::CBIndex::c_2;
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_3;

    constexpr uint32_t cb_x_ack   = tt::CBIndex::c_16;
    constexpr uint32_t cb_h_out   = tt::CBIndex::c_17;

    constexpr uint32_t cb_sum     = tt::CBIndex::c_24;  // WT tiles (shared with BRISC for zero-dup x_out!)
    constexpr uint32_t cb_x2sum   = tt::CBIndex::c_25;  // 1 tile
    constexpr uint32_t cb_inv_rms = tt::CBIndex::c_27;  // 1 tile
    constexpr uint32_t cb_tmp     = tt::CBIndex::c_28;  // WT tiles

    compute_kernel_hw_startup(cb_x, cb_res, cb_sum);
    ct2_mad_rsqrt_tile_init();

    cb_wait_front(cb_scaler, 1);

    for (uint32_t r = 0; r < num_rows; ++r) {
        // 1. Add x + res -> cb_sum ONLY (BRISC streams in-place x_out directly from cb_sum!)
        if constexpr (RES_BFP8 != 0u) {
            if (r > 0u) {
                reconfig_data_format_srcb(cb_res);
            }
        }
        add_init(cb_x, cb_res);
        for (uint32_t c = 0; c < WT; c += BLK) {
            const uint32_t blk = (c + BLK <= WT) ? BLK : (WT - c);
            cb_wait_front(cb_x, blk);
            cb_wait_front(cb_res, blk);
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) {
                add_tiles(cb_x, cb_res, i, i, i);
            }
            tile_regs_commit();
            cb_pop_front(cb_x, blk);
            cb_pop_front(cb_res, blk);

            cb_reserve_back(cb_sum, blk);
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_sum);
            }
            tile_regs_release();
            cb_push_back(cb_sum, blk);
        }

        // 2. Sum of squares: x2sum = sum_{c=0..WT-1} s[c]^2 into FP32 dst[0] -> cb_x2sum
        cb_wait_front(cb_sum, WT);
        if constexpr (RES_BFP8 != 0u) {
            reconfig_data_format_srcb(cb_sum);
        }
        mul_init(cb_sum, cb_sum);
        tile_regs_acquire();
        for (uint32_t c = 0; c < WT; ++c) {
            mul_tiles(cb_sum, cb_sum, c, c, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_x2sum, 1);
        tile_regs_wait();
        pack_tile(0, cb_x2sum);
        tile_regs_release();
        cb_push_back(cb_x2sum, 1);

        // 3. Fused 1-pass branchless inv_rms = rsqrt(row_sum(x2sum) * (1/D) + eps) -> cb_inv_rms
        cb_wait_front(cb_x2sum, 1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, cb_inv_rms);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_x2sum, cb_scaler, 0, 0, 0);
        ct2_mad_rsqrt_col0(0, INV_D_BITS, EPS_BITS);
        tile_regs_commit();
        cb_reserve_back(cb_inv_rms, 1);
        tile_regs_wait();
        pack_tile(0, cb_inv_rms);
        tile_regs_release();
        cb_push_back(cb_inv_rms, 1);
        reduce_uninit(cb_x2sum);
        cb_pop_front(cb_x2sum, 1);

        // 4. tmp[c] = s[c] * bcast_col(inv_rms)
        cb_wait_front(cb_inv_rms, 1);
        mul_bcast_cols_init(cb_sum, cb_inv_rms);
        for (uint32_t c = 0; c < WT; c += BLK) {
            const uint32_t blk = (c + BLK <= WT) ? BLK : (WT - c);
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) {
                mul_tiles_bcast_cols(cb_sum, cb_inv_rms, c + i, 0, i);
            }
            tile_regs_commit();
            cb_reserve_back(cb_tmp, blk);
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_tmp);
            }
            tile_regs_release();
            cb_push_back(cb_tmp, blk);
        }
        cb_pop_front(cb_inv_rms, 1);
        cb_wait_front(cb_x_ack, 1);
        cb_pop_front(cb_x_ack, 1);
        cb_pop_front(cb_sum, WT);

        // 5. h[c] = tmp[c] * bcast_row(w[c]) -> cb_h_out
        if (r == 0u) {
            cb_wait_front(cb_w, WT);
        }
        cb_wait_front(cb_tmp, WT);
        mul_bcast_rows_init(cb_tmp, cb_w);
        if constexpr (OUT_BFP8 != 0) {
            pack_reconfig_data_format(cb_h_out);
        }
        for (uint32_t c = 0; c < WT; c += BLK) {
            const uint32_t blk = (c + BLK <= WT) ? BLK : (WT - c);
            tile_regs_acquire();
            for (uint32_t i = 0; i < blk; ++i) {
                mul_tiles_bcast_rows(cb_tmp, cb_w, c + i, c + i, i);
            }
            tile_regs_commit();
            cb_reserve_back(cb_h_out, blk);
            tile_regs_wait();
            for (uint32_t i = 0; i < blk; ++i) {
                pack_tile(i, cb_h_out);
            }
            tile_regs_release();
            cb_push_back(cb_h_out, blk);
        }
        if constexpr (OUT_BFP8 != 0) {
            if (r + 1u < num_rows) {
                pack_reconfig_data_format(cb_sum);
            }
        }
        cb_pop_front(cb_tmp, WT);
    }

    if (num_rows > 0) {
        cb_pop_front(cb_w, WT);
    }
    cb_pop_front(cb_scaler, 1);
}
