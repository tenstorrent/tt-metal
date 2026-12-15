// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// TRISC compute kernel for ct2_enc_sdpa_concat (Q_BLK=4 batched phases + fast_exp + BFP8 P):
// Amortizes ALL unpack/math/pack reconfigs across 4 Q-tiles (128 query rows) at once!

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/compute_kernel_hw_startup.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
// 1-cycle Blackhole hardware SFPARECIP + 2 NR steps -> 23-bit exact FP32 reciprocal for x > 0 (VectorMode::C).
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

FORCE_INLINE void ct2_fast_recip_tile_init() {
    MATH(llk_math_eltwise_unary_sfpu_init<SfpuType::reciprocal>([]() {}));
}

FORCE_INLINE void ct2_fast_recip_col0(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, calculate_ct2_fast_recip_pos, (8), idst, VectorMode::C));
}

void kernel_main() {
    constexpr uint32_t B         = get_compile_time_arg_val(0);
    constexpr uint32_t H         = get_compile_time_arg_val(1);
    constexpr uint32_t TT        = get_compile_time_arg_val(2);  // 14
    constexpr uint32_t OUT_BFP8  = get_compile_time_arg_val(3);
    constexpr uint32_t FP32_ACC  = get_compile_time_arg_val(4);
    constexpr uint32_t Q_BLK     = get_compile_time_arg_val(5);
    constexpr uint32_t P_BFP8    = get_compile_time_arg_val(6);

    const uint32_t start_unit = get_arg_val<uint32_t>(0);
    const uint32_t num_units  = get_arg_val<uint32_t>(1);

    if (num_units == 0u) {
        return;
    }

    constexpr uint32_t cb_q       = tt::CBIndex::c_0;   // 24 tiles BFP8 (double-buffered 12)
    constexpr uint32_t cb_k       = tt::CBIndex::c_1;   // TT * 3 tiles BFP8
    constexpr uint32_t cb_v       = tt::CBIndex::c_2;   // TT * 3 tiles BF16/BFP8
    constexpr uint32_t cb_tv      = tt::CBIndex::c_3;   // 1 page int32 tv_lens
    constexpr uint32_t cb_mask    = tt::CBIndex::c_4;   // 1 tile BF16
    constexpr uint32_t cb_scaler  = tt::CBIndex::c_5;   // 1 tile BF16 (1.0f)

    constexpr uint32_t cb_out     = tt::CBIndex::c_16;  // 24 tiles BF16/BFP8

    constexpr uint32_t cb_s       = tt::CBIndex::c_24;  // 4*TT tiles BF16
    constexpr uint32_t cb_p       = tt::CBIndex::c_25;  // 4*TT tiles BFP8
    constexpr uint32_t cb_max     = tt::CBIndex::c_26;  // 4 tiles BF16
    constexpr uint32_t cb_inv_sum = tt::CBIndex::c_27;  // 4 tiles BF16
    constexpr uint32_t cb_o_raw   = tt::CBIndex::c_28;  // 12 tiles BF16
    constexpr uint32_t cb_tmp1    = tt::CBIndex::c_29;  // 4 tiles BF16

    constexpr uint32_t WT_H        = 3u;
    constexpr uint32_t Q_GRP_TILES = Q_BLK * WT_H;   // 12 or 18
    constexpr uint32_t KV_TILES    = TT * WT_H;      // 42
    constexpr uint32_t S_TILES     = Q_BLK * TT;     // 56
    constexpr uint32_t BLK_DST     = (FP32_ACC != 0u) ? 4u : 7u;

    compute_kernel_hw_startup(cb_k, cb_q, cb_s);

    cb_wait_front(cb_tv, 1);
    int32_t tv_arr[16];
    for (uint32_t b = 0; b < B; ++b) {
        tv_arr[b] = static_cast<int32_t>(read_tile_value(cb_tv, 0, b));
    }
    cb_pop_front(cb_tv, 1);

    cb_wait_front(cb_scaler, 1);

    const uint32_t end_unit = start_unit + num_units;
    uint32_t u = start_unit;
    while (u < end_unit) {
        const uint32_t bh = u / TT;
        const uint32_t qt_start = u % TT;
        const uint32_t bh_end = (bh + 1u) * TT;
        const uint32_t seg_end_u = (bh_end < end_unit) ? bh_end : end_unit;
        const uint32_t qt_end = seg_end_u - bh * TT;

        const uint32_t b = bh / H;
        const int32_t tv_raw = tv_arr[b];
        uint32_t tv = (tv_raw > 0) ? static_cast<uint32_t>(tv_raw) : 0u;
        if (tv > TT * 32u) {
            tv = TT * 32u;
        }
        const uint32_t n_k = (tv + 31u) >> 5;
        const uint32_t valid_qt_end = (qt_end < n_k) ? qt_end : n_k;
        const bool has_tail_mask = ((tv & 31u) != 0u);

        if (qt_start < valid_qt_end) {
            cb_wait_front(cb_k, KV_TILES);
            if (has_tail_mask) {
                cb_wait_front(cb_mask, 1);
            }
            bool v_waited = false;

            for (uint32_t qt = qt_start; qt < valid_qt_end; qt += Q_BLK) {
                const uint32_t grp = (qt + Q_BLK <= valid_qt_end) ? Q_BLK : (valid_qt_end - qt);
                cb_wait_front(cb_q, Q_GRP_TILES);

                // --- Step A: S[0..grp-1, 0..n_k-1] = Q[0..grp-1] @ K^T (ONE matmul_init for all grp!) ---
                cb_reserve_back(cb_s, S_TILES);
                if (has_tail_mask) {
                    cb_reserve_back(cb_tmp1, Q_BLK);
                }
                reconfig_data_format(cb_k, cb_q);
                matmul_init(cb_q, cb_k, /*transpose=*/1);
                for (uint32_t q = 0; q < grp; ++q) {
                    const uint32_t q_off = q * WT_H;
                    const uint32_t s_base = q * TT;
                    for (uint32_t t0 = 0; t0 < n_k; t0 += BLK_DST) {
                        const uint32_t cnt = (t0 + BLK_DST <= n_k) ? BLK_DST : (n_k - t0);
                        const bool is_last_blk = (t0 + cnt == n_k);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < cnt; ++i) {
                            const uint32_t k_off = (t0 + i) * WT_H;
                            matmul_tiles(cb_q, cb_k, q_off + 0, k_off + 0, i);
                            matmul_tiles(cb_q, cb_k, q_off + 1, k_off + 1, i);
                            matmul_tiles(cb_q, cb_k, q_off + 2, k_off + 2, i);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        if (!(has_tail_mask && is_last_blk)) {
                            for (uint32_t i = 0; i < cnt; ++i) {
                                pack_tile<true>(i, cb_s, s_base + t0 + i);
                            }
                        } else {
                            const uint32_t plain_cnt = cnt - 1u;
                            for (uint32_t i = 0; i < plain_cnt; ++i) {
                                pack_tile<true>(i, cb_s, s_base + t0 + i);
                            }
                            pack_tile<true>(plain_cnt, cb_tmp1, q);
                        }
                        tile_regs_release();
                    }
                }
                cb_pop_front(cb_q, Q_GRP_TILES);

                // Apply tail mask to ALL grp last-column tiles in ONE single DST acquire!
                if (has_tail_mask) {
                    cb_push_back(cb_tmp1, Q_BLK);
                    cb_wait_front(cb_tmp1, Q_BLK);
                    reconfig_data_format(cb_tmp1, cb_mask);
                    add_init(cb_tmp1, cb_mask);
                    tile_regs_acquire();
                    for (uint32_t q = 0; q < grp; ++q) {
                        add_tiles(cb_tmp1, cb_mask, q, 0, q);
                    }
                    tile_regs_commit();
                    cb_pop_front(cb_tmp1, Q_BLK);
                    tile_regs_wait();
                    for (uint32_t q = 0; q < grp; ++q) {
                        pack_tile<true>(q, cb_s, q * TT + (n_k - 1u));
                    }
                    tile_regs_release();
                }
                cb_push_back(cb_s, S_TILES);

                // --- Step B: row_max for ALL grp Q-tiles in ONE DST acquire! ---
                cb_wait_front(cb_s, S_TILES);
                if (!has_tail_mask) {
                    reconfig_data_format(cb_s, cb_scaler);
                }
                reduce_init<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, cb_max);
                tile_regs_acquire();
                for (uint32_t q = 0; q < grp; ++q) {
                    const uint32_t s_base = q * TT;
                    for (uint32_t t = 0; t < n_k; ++t) {
                        reduce_tile<PoolType::MAX, ReduceDim::REDUCE_ROW>(cb_s, cb_scaler, s_base + t, 0, q);
                    }
                }
                tile_regs_commit();
                cb_reserve_back(cb_max, Q_BLK);
                tile_regs_wait();
                for (uint32_t q = 0; q < grp; ++q) {
                    pack_tile<true>(q, cb_max, q);
                }
                tile_regs_release();
                cb_push_back(cb_max, Q_BLK);
                reduce_uninit(cb_s);

                // --- Step C: P[0..grp-1, 0..n_k-1] = exp(S - row_max) -> BFP8 cb_p ---
                cb_wait_front(cb_max, Q_BLK);
                cb_reserve_back(cb_p, S_TILES);
                sub_bcast_cols_init(cb_s, cb_max);
                exp_tile_init<true, 0x3F800000, InputClamping::None>();
                if constexpr (P_BFP8 != 0u) {
                    pack_reconfig_data_format(cb_p);
                }
                PACK((llk_pack_relu_config(ReluConfig::zero())));
                for (uint32_t q = 0; q < grp; ++q) {
                    const uint32_t s_base = q * TT;
                    for (uint32_t t0 = 0; t0 < n_k; t0 += BLK_DST) {
                        const uint32_t cnt = (t0 + BLK_DST <= n_k) ? BLK_DST : (n_k - t0);
                        tile_regs_acquire();
                        for (uint32_t i = 0; i < cnt; ++i) {
                            sub_tiles_bcast_cols(cb_s, cb_max, s_base + t0 + i, q, i);
                            exp_tile<true, false, InputClamping::None, 8>(i, VectorMode::RC);
                        }
                        tile_regs_commit();
                        tile_regs_wait();
                        for (uint32_t i = 0; i < cnt; ++i) {
                            pack_tile<true>(i, cb_p, s_base + t0 + i);
                        }
                        tile_regs_release();
                    }
                }
                PACK((llk_pack_relu_config(ReluConfig::none())));
                if constexpr (P_BFP8 != 0u) {
                    pack_reconfig_data_format(cb_inv_sum);
                }
                cb_push_back(cb_p, S_TILES);
                cb_pop_front(cb_s, S_TILES);
                cb_pop_front(cb_max, Q_BLK);

                // --- Step D: inv_sum = recip(row_sum(P)) for ALL grp Q-tiles in ONE DST acquire! ---
                cb_wait_front(cb_p, S_TILES);
                if constexpr (P_BFP8 != 0u) {
                    reconfig_data_format(cb_p, cb_scaler);
                }
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, cb_inv_sum);
                tile_regs_acquire();
                for (uint32_t q = 0; q < grp; ++q) {
                    const uint32_t p_base = q * TT;
                    for (uint32_t t = 0; t < n_k; ++t) {
                        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(cb_p, cb_scaler, p_base + t, 0, q);
                    }
                }
                ct2_fast_recip_tile_init();
                for (uint32_t q = 0; q < grp; ++q) {
                    ct2_fast_recip_col0(q);
                }
                tile_regs_commit();
                cb_reserve_back(cb_inv_sum, Q_BLK);
                tile_regs_wait();
                for (uint32_t q = 0; q < grp; ++q) {
                    pack_tile<true>(q, cb_inv_sum, q);
                }
                tile_regs_release();
                cb_push_back(cb_inv_sum, Q_BLK);
                reduce_uninit(cb_p);

                // --- Step E: O_raw[0..grp-1, 0..2] = P @ V (matmul_block ct=3, 2 Q-tiles = 6 DST regs when FP32_ACC==0!) ---
                if (!v_waited) {
                    cb_wait_front(cb_v, KV_TILES);
                    v_waited = true;
                }
                cb_reserve_back(cb_o_raw, Q_GRP_TILES);
                reconfig_data_format(cb_v, cb_p);
                matmul_block_init(cb_p, cb_v, /*transpose=*/0, WT_H, 1, 1);
                constexpr uint32_t Q_STEP = (FP32_ACC != 0u) ? 1u : 2u;
                for (uint32_t q = 0; q < grp; q += Q_STEP) {
                    const uint32_t q_cnt = (q + Q_STEP <= grp) ? Q_STEP : (grp - q);
                    tile_regs_acquire();
                    if (q_cnt == 2u) {
                        const uint32_t p0 = q * TT;
                        const uint32_t p1 = (q + 1u) * TT;
                        for (uint32_t t = 0; t < n_k; ++t) {
                            const uint32_t v_off = t * WT_H;
                            matmul_block(cb_p, cb_v, p0 + t, v_off, 0, 0, WT_H, 1, 1);
                            matmul_block(cb_p, cb_v, p1 + t, v_off, WT_H, 0, WT_H, 1, 1);
                        }
                    } else {
                        const uint32_t p0 = q * TT;
                        for (uint32_t t = 0; t < n_k; ++t) {
                            const uint32_t v_off = t * WT_H;
                            matmul_block(cb_p, cb_v, p0 + t, v_off, 0, 0, WT_H, 1, 1);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    const uint32_t o_base = q * WT_H;
                    const uint32_t n_pack = q_cnt * WT_H;
                    for (uint32_t i = 0; i < n_pack; ++i) {
                        pack_tile<true>(i, cb_o_raw, o_base + i);
                    }
                    tile_regs_release();
                }
                cb_pop_front(cb_p, S_TILES);
                cb_push_back(cb_o_raw, Q_GRP_TILES);

                // --- Step F: O[0..grp-1, 0..2] = O_raw * bcast_col(inv_sum) (2 Q-tiles per acquire!) ---
                cb_wait_front(cb_o_raw, Q_GRP_TILES);
                cb_wait_front(cb_inv_sum, Q_BLK);
                reconfig_data_format(cb_o_raw, cb_inv_sum);
                mul_bcast_cols_init(cb_o_raw, cb_inv_sum);
                if constexpr (OUT_BFP8 != 0u) {
                    pack_reconfig_data_format(cb_out);
                }
                for (uint32_t q = 0; q < grp; q += Q_STEP) {
                    const uint32_t q_cnt = (q + Q_STEP <= grp) ? Q_STEP : (grp - q);
                    tile_regs_acquire();
                    for (uint32_t qi = 0; qi < q_cnt; ++qi) {
                        const uint32_t qq = q + qi;
                        const uint32_t o_base = qq * WT_H;
                        const uint32_t d_base = qi * WT_H;
                        mul_tiles_bcast_cols(cb_o_raw, cb_inv_sum, o_base + 0, qq, d_base + 0);
                        mul_tiles_bcast_cols(cb_o_raw, cb_inv_sum, o_base + 1, qq, d_base + 1);
                        mul_tiles_bcast_cols(cb_o_raw, cb_inv_sum, o_base + 2, qq, d_base + 2);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    for (uint32_t qi = 0; qi < q_cnt; ++qi) {
                        const uint32_t d_base = qi * WT_H;
                        cb_reserve_back(cb_out, WT_H);
                        pack_tile(d_base + 0, cb_out);
                        pack_tile(d_base + 1, cb_out);
                        pack_tile(d_base + 2, cb_out);
                        cb_push_back(cb_out, WT_H);
                    }
                    tile_regs_release();
                }
                if constexpr (OUT_BFP8 != 0u) {
                    pack_reconfig_data_format(cb_s);
                }
                cb_pop_front(cb_o_raw, Q_GRP_TILES);
                cb_pop_front(cb_inv_sum, Q_BLK);
            }

            if (has_tail_mask) {
                cb_pop_front(cb_mask, 1);
            }
            cb_pop_front(cb_k, KV_TILES);
            cb_pop_front(cb_v, KV_TILES);
        }

        u = seg_end_u;
    }

    cb_pop_front(cb_scaler, 1);
}
