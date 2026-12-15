// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// TRISC compute kernel for ct2_dec_cross_sdpa (supports SEQS_PER_CORE >= 1):
// Keeps cb_cur_pos, cb_scaler, and (if FUSE_QNORM) cb_qn resident in L1 across all SEQS_PER_CORE seqs!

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
    // Only rows 0..7 (H=8 heads) are active -> 4 iterations on Face 0 (VectorMode::C skips col 16..31).
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_mad_rsqrt, (4), idst, VectorMode::C, inv_d_bits, eps_bits));
}

FORCE_INLINE void ct2_fast_recip_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>([]() {}));
}

FORCE_INLINE void ct2_fast_recip_col0(uint32_t idst) {
    // Only rows 0..7 (H=8 heads) are active -> 4 iterations.
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_fast_recip_pos, (4), idst, VectorMode::C));
}

void kernel_main() {
    constexpr uint32_t KV            = get_compile_time_arg_val(0);
    constexpr uint32_t SCALE_BITS    = get_compile_time_arg_val(1);  // float32 bits of 1/sqrt(128)
    constexpr uint32_t FUSE_QNORM    = get_compile_time_arg_val(2);
    constexpr uint32_t INV_HD_BITS   = get_compile_time_arg_val(3);  // float32 bits of 1/128
    constexpr uint32_t EPS_BITS      = get_compile_time_arg_val(4);  // float32 bits of eps
    constexpr uint32_t SEQS_PER_CORE = get_compile_time_arg_val(5);
    constexpr uint32_t NUM_CORES     = get_compile_time_arg_val(6);
    const uint32_t core_id           = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_q_in     = tt::CBIndex::c_0;
    constexpr uint32_t cb_k        = tt::CBIndex::c_1;
    constexpr uint32_t cb_v        = tt::CBIndex::c_2;
    constexpr uint32_t cb_cur_pos  = tt::CBIndex::c_3;
    constexpr uint32_t cb_mask     = tt::CBIndex::c_4;
    constexpr uint32_t cb_scaler   = tt::CBIndex::c_5;
    constexpr uint32_t cb_qn       = tt::CBIndex::c_8;

    constexpr uint32_t cb_out_h    = tt::CBIndex::c_16;

    constexpr uint32_t cb_q_scaled = tt::CBIndex::c_24;
    constexpr uint32_t cb_s        = tt::CBIndex::c_25;
    constexpr uint32_t cb_p        = tt::CBIndex::c_26;
    constexpr uint32_t cb_max      = tt::CBIndex::c_27;
    constexpr uint32_t cb_inv_sum  = tt::CBIndex::c_28;
    constexpr uint32_t cb_o_raw    = tt::CBIndex::c_29;
    constexpr uint32_t cb_tmp1     = tt::CBIndex::c_30;

    compute_kernel_hw_startup(cb_q_in, cb_q_in, cb_q_scaled);

    // Wait ONCE for shared pos_dev, scaler, and (if FUSE_QNORM) cqn_scaled
    cb_wait_front(cb_cur_pos, 1);
    cb_wait_front(cb_scaler, 1);
    if constexpr (FUSE_QNORM == 1u) {
        cb_wait_front(cb_qn, 4);
    }

    for (uint32_t s = 0; s < SEQS_PER_CORE; ++s) {
        const uint32_t b = s * NUM_CORES + core_id;
        const int32_t pos_val = static_cast<int32_t>(read_tile_value(cb_cur_pos, 0, b));

        if constexpr (FUSE_QNORM == 0u) {
            cb_wait_front(cb_q_in, 4);
            if (pos_val < 0) {
                cb_pop_front(cb_q_in, 4);
                continue;
            }
        } else {
            if (s == 0u) {
                cb_wait_front(cb_q_in, 4);
                if (pos_val < 0) {
                    cb_pop_front(cb_q_in, 4);
                    continue;
                }
            } else {
                if (pos_val < 0) {
                    continue;
                }
                cb_wait_front(cb_q_in, 4);
            }
        }

        const uint32_t cpos = static_cast<uint32_t>(pos_val);
        const uint32_t n_tiles = (cpos >> 5) + 1u;
        const uint32_t n_blocks = (n_tiles + 1u) >> 1;
        const bool has_tail_mask = ((cpos & 31u) != 31u);

        // 2. Prepare Q_scaled [32, 128]
        if (s > 0u) {
            reconfig_data_format(cb_q_in, cb_q_in);
        }
        if constexpr (FUSE_QNORM == 1u) {
            // 2a. x2sum = sum_{c=0..3} q[c]^2 into FP32 dst[0] -> cb_tmp1
            mul_init(cb_q_in, cb_q_in);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4u; ++c) {
                mul_tiles(cb_q_in, cb_q_in, c, c, 0);
            }
            tile_regs_commit();
            cb_reserve_back(cb_tmp1, 1);
            tile_regs_wait();
            pack_tile(0, cb_tmp1);
            tile_regs_release();
            cb_push_back(cb_tmp1, 1);

            // 2b. inv_rms = rsqrt(row_sum(x2sum) * (1/128) + eps) -> cb_max
            cb_wait_front(cb_tmp1, 1);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp1, cb_scaler, cb_max);
            tile_regs_acquire();
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_tmp1, cb_scaler, 0, 0, 0);
            ct2_mad_rsqrt_tile_init();
            ct2_mad_rsqrt_col0(0, INV_HD_BITS, EPS_BITS);
            tile_regs_commit();
            cb_reserve_back(cb_max, 1);
            tile_regs_wait();
            pack_tile(0, cb_max);
            tile_regs_release();
            cb_push_back(cb_max, 1);
            reduce_uninit(cb_tmp1);
            cb_pop_front(cb_tmp1, 1);

            // 2c. q_norm[c] = q[c] * bcast_col(inv_rms) -> cb_o_raw
            cb_wait_front(cb_max, 1);
            mul_bcast_cols_init(cb_q_in, cb_max);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4u; ++c) {
                mul_tiles_bcast_cols(cb_q_in, cb_max, c, 0, c);
            }
            tile_regs_commit();
            cb_reserve_back(cb_o_raw, 4);
            tile_regs_wait();
            for (uint32_t c = 0; c < 4u; ++c) {
                pack_tile(c, cb_o_raw);
            }
            tile_regs_release();
            cb_push_back(cb_o_raw, 4);
            cb_pop_front(cb_q_in, 4);
            cb_pop_front(cb_max, 1);

            // 2d. q_scaled[c] = q_norm[c] * bcast_row(cqn_scaled[c]) -> cb_q_scaled
            cb_wait_front(cb_o_raw, 4);
            mul_bcast_rows_init(cb_o_raw, cb_qn);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4u; ++c) {
                mul_tiles_bcast_rows(cb_o_raw, cb_qn, c, c, c);
            }
            tile_regs_commit();
            cb_reserve_back(cb_q_scaled, 4);
            tile_regs_wait();
            for (uint32_t c = 0; c < 4u; ++c) {
                pack_tile(c, cb_q_scaled);
            }
            tile_regs_release();
            cb_push_back(cb_q_scaled, 4);
            cb_pop_front(cb_o_raw, 4);
        } else {
            copy_init(cb_q_in);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4u; ++c) {
                copy_tile(cb_q_in, c, c);
            }
            binop_with_scalar_tile_init();
            for (uint32_t c = 0; c < 4u; ++c) {
                mul_unary_tile(c, SCALE_BITS);
            }
            tile_regs_commit();
            cb_pop_front(cb_q_in, 4);
            cb_reserve_back(cb_q_scaled, 4);
            tile_regs_wait();
            for (uint32_t c = 0; c < 4u; ++c) {
                pack_tile(c, cb_q_scaled);
            }
            tile_regs_release();
            cb_push_back(cb_q_scaled, 4);
        }

        cb_wait_front(cb_q_scaled, 4);
        if (has_tail_mask) {
            cb_wait_front(cb_mask, 1);
        }

        // 3. Process all KV heads in lockstep with NCRISC and BRISC
        for (uint32_t hi = 0; hi < KV; ++hi) {
            // --- Step A: S[0..n_tiles-1] = Q_scaled @ K[h]^T (batched 2 blocks = 4 tiles per DST sync!) ---
            cb_reserve_back(cb_s, 16);
            reconfig_data_format(cb_k, cb_q_scaled);
            matmul_init(cb_q_scaled, cb_k, /*transpose=*/1);
            for (uint32_t blk = 0; blk < n_blocks; blk += 2u) {
                const uint32_t b_cnt = (blk + 2u <= n_blocks) ? 2u : 1u;
                const uint32_t t0 = blk * 2u;
                uint32_t tot_rt = 0u;
                tile_regs_acquire();
                for (uint32_t j = 0; j < b_cnt; ++j) {
                    const uint32_t cur_blk = blk + j;
                    const uint32_t rt_cnt = ((cur_blk * 2u + 2u) <= n_tiles) ? 2u : 1u;
                    cb_wait_front(cb_k, 8);
                    for (uint32_t rt = 0; rt < rt_cnt; ++rt) {
                        for (uint32_t c = 0; c < 4u; ++c) {
                            matmul_tiles(cb_q_scaled, cb_k, c, rt * 4u + c, tot_rt + rt);
                        }
                    }
                    cb_pop_front(cb_k, 8);
                    tot_rt += rt_cnt;
                }
                tile_regs_commit();

                const bool mask_last = has_tail_mask && (blk + b_cnt == n_blocks);
                if (!mask_last) {
                    tile_regs_wait();
                    for (uint32_t r = 0; r < tot_rt; ++r) {
                        pack_tile<true>(r, cb_s, t0 + r);
                    }
                    tile_regs_release();
                } else {
                    const uint32_t plain_cnt = tot_rt - 1u;
                    cb_reserve_back(cb_tmp1, 1);
                    tile_regs_wait();
                    for (uint32_t r = 0; r < plain_cnt; ++r) {
                        pack_tile<true>(r, cb_s, t0 + r);
                    }
                    pack_tile(plain_cnt, cb_tmp1);
                    tile_regs_release();
                    cb_push_back(cb_tmp1, 1);

                    cb_wait_front(cb_tmp1, 1);
                    reconfig_data_format(cb_tmp1, cb_mask);
                    add_init(cb_tmp1, cb_mask);
                    tile_regs_acquire();
                    add_tiles(cb_tmp1, cb_mask, 0, 0, 0);
                    tile_regs_commit();
                    cb_pop_front(cb_tmp1, 1);
                    tile_regs_wait();
                    pack_tile<true>(0, cb_s, n_tiles - 1u);
                    tile_regs_release();
                }
            }
            cb_push_back(cb_s, 16);

            // --- Step B: Exact row_max across all n_tiles in ONE DST pass ---
            cb_wait_front(cb_s, 16);
            if (!has_tail_mask) {
                reconfig_data_format(cb_s, cb_scaler);
            }
            reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, cb_max);
            tile_regs_acquire();
            for (uint32_t t = 0; t < n_tiles; ++t) {
                reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, t, 0, 0);
            }
            tile_regs_commit();
            cb_reserve_back(cb_max, 1);
            tile_regs_wait();
            pack_tile(0, cb_max);
            tile_regs_release();
            cb_push_back(cb_max, 1);
            reduce_uninit(cb_s);

            // --- Step C: P[t] = exp(S[t] - bcast_col(row_max)), 4 iters (rows 0..7 ONLY!) ---
            cb_wait_front(cb_max, 1);
            cb_reserve_back(cb_p, 16);
            sub_bcast_cols_init(cb_s, cb_max);
            exp_tile_init<true, 0x3F800000, InputClamping::None>();
            PACK((llk_pack_relu_config(ReluConfig::zero())));
            for (uint32_t t = 0; t < n_tiles; t += 4u) {
                const uint32_t cnt = (t + 4u <= n_tiles) ? 4u : (n_tiles - t);
                tile_regs_acquire();
                for (uint32_t i = 0; i < cnt; ++i) {
                    sub_tiles_bcast_cols(cb_s, cb_max, t + i, 0, i);
                    exp_tile<true, false, InputClamping::None, 8>(i, VectorMode::R);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t i = 0; i < cnt; ++i) {
                    pack_tile<true>(i, cb_p, t + i);
                }
                tile_regs_release();
            }
            PACK((llk_pack_relu_config(ReluConfig::none())));
            cb_push_back(cb_p, 16);
            cb_pop_front(cb_s, 16);
            cb_pop_front(cb_max, 1);

            // --- Step D: inv_sum = recip(row_sum(P[0..n_tiles-1])) in ONE DST pass ---
            cb_wait_front(cb_p, 16);
            reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, cb_inv_sum);
            tile_regs_acquire();
            for (uint32_t t = 0; t < n_tiles; ++t) {
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, t, 0, 0);
            }
            ct2_fast_recip_tile_init();
            ct2_fast_recip_col0(0);
            tile_regs_commit();
            cb_reserve_back(cb_inv_sum, 1);
            tile_regs_wait();
            pack_tile(0, cb_inv_sum);
            tile_regs_release();
            cb_push_back(cb_inv_sum, 1);
            reduce_uninit(cb_p);

            // --- Step E: O_raw[0..3] = sum_t P[t] @ V[h, t] directly in FP32 DST (matmul_block ct=4!) ---
            reconfig_data_format(cb_v, cb_p);
            matmul_block_init(cb_p, cb_v, /*transpose=*/0, 4, 1, 1);
            tile_regs_acquire();
            for (uint32_t blk = 0; blk < n_blocks; ++blk) {
                cb_wait_front(cb_v, 8);
                const uint32_t rt_cnt = ((blk * 2u + 2u) <= n_tiles) ? 2u : 1u;
                for (uint32_t rt = 0; rt < rt_cnt; ++rt) {
                    const uint32_t t = blk * 2u + rt;
                    matmul_block(cb_p, cb_v, t, rt * 4u, 0, 0, 4, 1, 1);
                }
                cb_pop_front(cb_v, 8);
            }
            tile_regs_commit();
            cb_pop_front(cb_p, 16);
            cb_reserve_back(cb_o_raw, 4);
            tile_regs_wait();
            for (uint32_t c = 0; c < 4u; ++c) {
                pack_tile(c, cb_o_raw);
            }
            tile_regs_release();
            cb_push_back(cb_o_raw, 4);

            // --- Step F: O[0..3] = O_raw[0..3] * bcast_col(inv_sum) -> cb_out_h ---
            cb_wait_front(cb_o_raw, 4);
            cb_wait_front(cb_inv_sum, 1);
            reconfig_data_format(cb_o_raw, cb_inv_sum);
            mul_bcast_cols_init(cb_o_raw, cb_inv_sum);
            tile_regs_acquire();
            for (uint32_t c = 0; c < 4u; ++c) {
                mul_tiles_bcast_cols(cb_o_raw, cb_inv_sum, c, 0, c);
            }
            tile_regs_commit();
            cb_pop_front(cb_o_raw, 4);
            cb_pop_front(cb_inv_sum, 1);
            cb_reserve_back(cb_out_h, 4);
            tile_regs_wait();
            for (uint32_t c = 0; c < 4u; ++c) {
                pack_tile(c, cb_out_h);
            }
            tile_regs_release();
            cb_push_back(cb_out_h, 4);
        }

        if (has_tail_mask) {
            cb_pop_front(cb_mask, 1);
        }
        cb_pop_front(cb_q_scaled, 4);
    }

    cb_pop_front(cb_cur_pos, 1);
    cb_pop_front(cb_scaler, 1);
    if constexpr (FUSE_QNORM == 1u) {
        cb_pop_front(cb_qn, 4);
    }
}
