// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn threshold computation compute kernel.
//
// Runs in FP32 DST full-sync (8 FP32 DST tiles). Supports both:
//   - IS_EXACT == 0 ("diag", Paper Eq. 15, HiFi2):
//       Phase 1: single tile_regs_acquire() over the entire kc[head] stream accumulating
//                sum_K = sum_j k_j in DST[0..DHt-1] (FPU matmul) and sum_K2 = sum_j k_j^2
//                in DST[4..4+DHt-1] (FPU ELWMUL), then scales sum_K -> mu_K via SFPU mul_unary_tile.
//       Phase 2: v_K = relu((1 / N_valid) * ones_f32 @ sum_K2 - mu_K^2).
//       Phase 3: per Q tile row, computes q_f32 + q_sq in 1 acquire (FPU ELWMUL), then
//                mu_raw = q_f32 @ mu_K^T, var_raw = q_sq @ v_K^T, and finalizes
//                tau_raw = mu_raw + tau * sqrt(max(var_raw, 0) + eps_raw) directly on SFPU (23-bit IEEE FP32).
//   - IS_EXACT == 1 ("exact", Paper Eq. 5, HiFi4):
//       Full D x D covariance Cov_K = (1 / N_valid) * sum_j k_j k_j^T - mu_K mu_K^T,
//       mu_raw = q_i . mu_K, var_raw = q_i^T Cov_K q_i, finalized to tau_raw on SFPU.
//
// Outputs 1 finalized FP32 tau_raw tile (values in col 0) per Q tile row to cb_out_stats for the writer.
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_BLOCK_TILES, 2 TOTAL_K_BLOCK_TILES, 3 HEAD_DIM_TILES,
//   4 RING_SIZE, 5 LOCAL_SEQ_LEN, 6 BLOCK_SIZE, 7 GRID_X, 8 GRID_Y,
//   9 IS_EXACT, 10 HAS_LOGICAL_N_TENSOR, 11 KC_BATCH.
// Common runtime args:
//   0 tau (fp32 bits), 1 eps_raw (fp32 bits).

#include <cstdint>

#include "api/compute/cb_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "internal/tt-1xx/cache.h"

namespace {

constexpr uint32_t cb_kc = 0;
constexpr uint32_t cb_q_bar = 1;
constexpr uint32_t cb_ones = 2;
constexpr uint32_t cb_meta = 3;
// Diag-only constant CB
constexpr uint32_t cb_ones_f32 = 5;
// Exact-only constant CBs
constexpr uint32_t cb_eye = 5;
constexpr uint32_t cb_eye_f32 = 6;
constexpr uint32_t cb_col_ones_f32 = 7;
// Shared intermediate CBs
constexpr uint32_t cb_sum_k = 8;
constexpr uint32_t cb_q_f32 = 9;
// Diag-only intermediate CBs
constexpr uint32_t cb_sum_k2 = 10;
constexpr uint32_t cb_var_k = 11;
constexpr uint32_t cb_q_sq = 12;
// Exact-only intermediate CBs
constexpr uint32_t cb_kc_t = 10;
constexpr uint32_t cb_m2_k = 11;
constexpr uint32_t cb_mu_k_t = 12;
constexpr uint32_t cb_proj = 13;
constexpr uint32_t cb_prod_sum = 14;
// Output CB
constexpr uint32_t cb_out_stats = 16;

inline uint32_t min_u(uint32_t a, uint32_t b) { return a < b ? a : b; }

}  // namespace

void kernel_main() {
    constexpr uint32_t NUM_HEADS = get_compile_time_arg_val(0);
    constexpr uint32_t SHARD_BLOCK_TILES = get_compile_time_arg_val(1);
    constexpr uint32_t TOTAL_K_BLOCK_TILES = get_compile_time_arg_val(2);
    constexpr uint32_t HEAD_DIM_TILES = get_compile_time_arg_val(3);
    constexpr uint32_t GRID_X = get_compile_time_arg_val(7);
    constexpr uint32_t GRID_Y = get_compile_time_arg_val(8);
    constexpr uint32_t IS_EXACT = get_compile_time_arg_val(9);
    constexpr uint32_t KC_BATCH = get_compile_time_arg_val(11);

    static_assert(HEAD_DIM_TILES <= 4, "HEAD_DIM_TILES must fit in 4 FP32 DST tiles (D <= 128)");

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    const uint32_t head_start = core_index * NUM_HEADS / NUM_CORES;
    const uint32_t head_count = (core_index + 1) * NUM_HEADS / NUM_CORES - head_start;
    if (head_count == 0) {
        return;
    }

    const uint32_t tau_bits = get_common_arg_val<uint32_t>(0);
    const uint32_t eps_raw_bits = get_common_arg_val<uint32_t>(1);

    // Start hardware with srcB = cb_ones (bf16), srcA = cb_kc (bf16 or bfp8_b), packer = cb_sum_k (fp32).
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_ones, cb_kc, cb_sum_k);

    CircularBuffer kc_cb(cb_kc);
    CircularBuffer q_bar_cb(cb_q_bar);
    CircularBuffer ones_cb(cb_ones);
    CircularBuffer meta_cb(cb_meta);
    CircularBuffer sum_k_cb(cb_sum_k);
    CircularBuffer q_f32_cb(cb_q_f32);
    CircularBuffer out_stats_cb(cb_out_stats);

    meta_cb.wait_front(1);
    const volatile uint32_t* meta =
        reinterpret_cast<const volatile uint32_t*>(ckernel::get_tile_address(cb_meta, 0));
    invalidate_l1_cache();
    const uint32_t inv_n_bits = meta[0];
    meta_cb.pop_front(1);

    ones_cb.wait_front(1);
    if constexpr (IS_EXACT == 0) {
        CircularBuffer(cb_ones_f32).wait_front(1);
    } else {
        CircularBuffer(cb_eye).wait_front(1);
        CircularBuffer(cb_eye_f32).wait_front(1);
        CircularBuffer(cb_col_ones_f32).wait_front(1);
    }

    constexpr uint32_t KC_SLOT_TILES = KC_BATCH * HEAD_DIM_TILES;
    constexpr uint32_t M2_TILES = HEAD_DIM_TILES * HEAD_DIM_TILES;

    // Evaluates DST[dst_mu] = DST[dst_mu] + tau * sqrt(max(DST[dst_var], 0) + eps_raw) on SFPU (exact 23-bit FP32).
    auto finalize_tau_raw = [&](uint32_t dst_mu, uint32_t dst_var) {
        relu_tile_init();
        relu_tile(dst_var);
        binop_with_scalar_tile_init();
        add_unary_tile(dst_var, eps_raw_bits, VectorMode::C);
        sqrt_tile_init();
        sqrt_tile<false>(dst_var);
        binop_with_scalar_tile_init();
        mul_unary_tile(dst_var, tau_bits, VectorMode::C);
        add_binary_tile_init();
        add_binary_tile(dst_mu, dst_var, dst_mu);
    };

    for (uint32_t head = head_start; head < head_start + head_count; ++head) {
        // ---- Phase 1 & Phase 2: stream kc[head] once to compute mu_K and v_K (diag) or Cov_K (exact).
        if constexpr (IS_EXACT == 0) {
            CircularBuffer sum_k2_cb(cb_sum_k2);
            CircularBuffer var_k_cb(cb_var_k);

            // Single tile_regs_acquire() across all kc batches:
            //   DST[0..DHt-1]     = sum_j k_j (row 0) -> scaled by inv_n_bits -> mu_K
            //   DST[4..4+DHt-1]   = sum_j k_j^2 (all rows) via FPU ELWMUL accumulation
            sum_k_cb.reserve_back(HEAD_DIM_TILES);
            sum_k2_cb.reserve_back(HEAD_DIM_TILES);
            tile_regs_acquire();
            for (uint32_t t0 = 0; t0 < TOTAL_K_BLOCK_TILES; t0 += KC_BATCH) {
                const uint32_t rows = min_u(KC_BATCH, TOTAL_K_BLOCK_TILES - t0);
                kc_cb.wait_front(KC_SLOT_TILES);

                reconfig_data_format(cb_kc, cb_ones);
                matmul_init(cb_ones, cb_kc, 0);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        matmul_tiles(cb_ones, cb_kc, 0, r * HEAD_DIM_TILES + d, d);
                    }
                }

                reconfig_data_format(cb_kc, cb_kc);
                mul_init(cb_kc, cb_kc, /*acc_to_dest=*/true);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        mul_tiles(cb_kc, cb_kc, r * HEAD_DIM_TILES + d, r * HEAD_DIM_TILES + d, 4 + d);
                    }
                }

                kc_cb.pop_front(KC_SLOT_TILES);
            }
            binop_with_scalar_tile_init();
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                mul_unary_tile(d, inv_n_bits, VectorMode::R);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_sum_k);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                pack_tile<true>(d, cb_sum_k, d);
                pack_tile<true>(4 + d, cb_sum_k2, d);
            }
            tile_regs_release();
            sum_k_cb.push_back(HEAD_DIM_TILES);
            sum_k2_cb.push_back(HEAD_DIM_TILES);
            sum_k_cb.wait_front(HEAD_DIM_TILES);
            sum_k2_cb.wait_front(HEAD_DIM_TILES);

            // Phase 2 (diag): v_K = relu((1 / N_valid) * ones_f32 @ sum_k2 - mu_K^2).
            var_k_cb.reserve_back(HEAD_DIM_TILES);
            tile_regs_acquire();
            reconfig_data_format(cb_sum_k2, cb_ones_f32);
            matmul_init(cb_ones_f32, cb_sum_k2, 0);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                matmul_tiles(cb_ones_f32, cb_sum_k2, 0, d, d);
            }
            binop_with_scalar_tile_init();
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                mul_unary_tile(d, inv_n_bits, VectorMode::R);
            }
            reconfig_data_format_srca(cb_sum_k);
            copy_init(cb_sum_k);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                copy_tile(cb_sum_k, d, 4 + d);
            }
            mul_binary_tile_init();
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                mul_binary_tile(4 + d, 4 + d, 4 + d);
            }
            sub_binary_tile_init();
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                sub_binary_tile(d, 4 + d, d);
            }
            relu_tile_init();
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                relu_tile(d);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_var_k);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                pack_tile<true>(d, cb_var_k, d);
            }
            tile_regs_release();
            sum_k2_cb.pop_front(HEAD_DIM_TILES);
            var_k_cb.push_back(HEAD_DIM_TILES);
            var_k_cb.wait_front(HEAD_DIM_TILES);
        } else {
            CircularBuffer kc_t_cb(cb_kc_t);
            CircularBuffer m2_k_cb(cb_m2_k);
            CircularBuffer mu_k_t_cb(cb_mu_k_t);

            for (uint32_t t0 = 0; t0 < TOTAL_K_BLOCK_TILES; t0 += KC_BATCH) {
                const uint32_t rows = min_u(KC_BATCH, TOTAL_K_BLOCK_TILES - t0);
                const bool is_first = (t0 == 0);
                const bool is_last = (t0 + rows == TOTAL_K_BLOCK_TILES);

                kc_cb.wait_front(KC_SLOT_TILES);

                // 1a (exact): Update sum_K (row 0 of cb_sum_k); on the last batch scale by inv_n_bits -> mu_K.
                sum_k_cb.reserve_back(HEAD_DIM_TILES);
                tile_regs_acquire();
                if (!is_first) {
                    reconfig_data_format_srca(cb_sum_k);
                    copy_init(cb_sum_k);
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        copy_tile(cb_sum_k, d, d);
                    }
                }
                reconfig_data_format(cb_kc, cb_ones);
                matmul_init(cb_ones, cb_kc, 0);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        matmul_tiles(cb_ones, cb_kc, 0, r * HEAD_DIM_TILES + d, d);
                    }
                }
                if (is_last) {
                    binop_with_scalar_tile_init();
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        mul_unary_tile(d, inv_n_bits, VectorMode::R);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_sum_k);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    pack_tile<true>(d, cb_sum_k, d);
                }
                tile_regs_release();
                if (!is_first) {
                    sum_k_cb.pop_front(HEAD_DIM_TILES);
                }
                sum_k_cb.push_back(HEAD_DIM_TILES);
                sum_k_cb.wait_front(HEAD_DIM_TILES);

                // 1b (exact): transpose kc batch into cb_kc_t via I @ kc^T.
                kc_t_cb.reserve_back(KC_SLOT_TILES);
                for (uint32_t r = 0; r < rows; ++r) {
                    tile_regs_acquire();
                    reconfig_data_format(cb_kc, cb_eye);
                    matmul_init(cb_eye, cb_kc, 1);
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        matmul_tiles(cb_eye, cb_kc, 0, r * HEAD_DIM_TILES + d, d);
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_kc_t);
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        pack_tile<true>(d, cb_kc_t, r * HEAD_DIM_TILES + d);
                    }
                    tile_regs_release();
                }
                kc_t_cb.push_back(KC_SLOT_TILES);
                kc_t_cb.wait_front(KC_SLOT_TILES);

                // 1c (exact): accumulate M2_K[d1, d2] += sum_r kc_t[r, d1] @ kc[r, d2]; scale by inv_n_bits on last.
                m2_k_cb.reserve_back(M2_TILES);
                for (uint32_t d1 = 0; d1 < HEAD_DIM_TILES; ++d1) {
                    tile_regs_acquire();
                    if (!is_first) {
                        reconfig_data_format_srca(cb_m2_k);
                        copy_init(cb_m2_k);
                        for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                            copy_tile(cb_m2_k, d1 * HEAD_DIM_TILES + d2, d2);
                        }
                    }
                    reconfig_data_format(cb_kc, cb_kc_t);
                    matmul_init(cb_kc_t, cb_kc, 0);
                    for (uint32_t r = 0; r < rows; ++r) {
                        for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                            matmul_tiles(cb_kc_t, cb_kc, r * HEAD_DIM_TILES + d1, r * HEAD_DIM_TILES + d2, d2);
                        }
                    }
                    if (is_last) {
                        binop_with_scalar_tile_init();
                        for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                            mul_unary_tile(d2, inv_n_bits);
                        }
                    }
                    tile_regs_commit();
                    tile_regs_wait();
                    pack_reconfig_data_format(cb_m2_k);
                    for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                        pack_tile<true>(d2, cb_m2_k, d1 * HEAD_DIM_TILES + d2);
                    }
                    tile_regs_release();
                }
                if (!is_first) {
                    m2_k_cb.pop_front(M2_TILES);
                }
                m2_k_cb.push_back(M2_TILES);
                m2_k_cb.wait_front(M2_TILES);
                kc_t_cb.pop_front(KC_SLOT_TILES);
                kc_cb.pop_front(KC_SLOT_TILES);
            }

            // Phase 2 (exact): Transpose mu_K (row 0 -> col 0) via eye_f32 @ mu_K^T.
            mu_k_t_cb.reserve_back(HEAD_DIM_TILES);
            tile_regs_acquire();
            reconfig_data_format(cb_sum_k, cb_eye_f32);
            matmul_init(cb_eye_f32, cb_sum_k, 1);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                matmul_tiles(cb_eye_f32, cb_sum_k, 0, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(cb_mu_k_t);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                pack_tile<true>(d, cb_mu_k_t, d);
            }
            tile_regs_release();
            mu_k_t_cb.push_back(HEAD_DIM_TILES);
            mu_k_t_cb.wait_front(HEAD_DIM_TILES);

            // Center in FP32 DST: Cov_K[d1, d2] = M2_K[d1, d2] - mu_K^T[d1] @ mu_K[d2].
            m2_k_cb.reserve_back(M2_TILES);
            for (uint32_t d1 = 0; d1 < HEAD_DIM_TILES; ++d1) {
                tile_regs_acquire();
                reconfig_data_format_srca(cb_m2_k);
                copy_init(cb_m2_k);
                for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                    copy_tile(cb_m2_k, d1 * HEAD_DIM_TILES + d2, d2);
                }
                reconfig_data_format(cb_sum_k, cb_mu_k_t);
                matmul_init(cb_mu_k_t, cb_sum_k, 0);
                for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                    matmul_tiles(cb_mu_k_t, cb_sum_k, d1, d2, 4 + d2);
                }
                sub_binary_tile_init();
                for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                    sub_binary_tile(d2, 4 + d2, d2);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_m2_k);
                for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                    pack_tile<true>(d2, cb_m2_k, d1 * HEAD_DIM_TILES + d2);
                }
                tile_regs_release();
            }
            m2_k_cb.pop_front(M2_TILES);
            m2_k_cb.push_back(M2_TILES);
            m2_k_cb.wait_front(M2_TILES);
            mu_k_t_cb.pop_front(HEAD_DIM_TILES);
        }

        // ---- Phase 3: per Q tile row, produce 1 finalized FP32 tau_raw tile (col 0) for the writer.
        for (uint32_t qt = 0; qt < SHARD_BLOCK_TILES; ++qt) {
            q_bar_cb.wait_front(HEAD_DIM_TILES);

            if constexpr (IS_EXACT == 0) {
                CircularBuffer q_sq_cb(cb_q_sq);

                // Single acquire: q_bar -> cb_q_f32 (DST[0..DHt-1]) and q_bar^2 -> cb_q_sq (DST[4..4+DHt-1], FPU ELWMUL).
                q_f32_cb.reserve_back(HEAD_DIM_TILES);
                q_sq_cb.reserve_back(HEAD_DIM_TILES);
                tile_regs_acquire();
                reconfig_data_format(cb_q_bar, cb_q_bar);
                copy_init(cb_q_bar);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    copy_tile(cb_q_bar, d, d);
                }
                mul_init(cb_q_bar, cb_q_bar, /*acc_to_dest=*/true);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    mul_tiles(cb_q_bar, cb_q_bar, d, d, 4 + d);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_q_f32);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    pack_tile<true>(d, cb_q_f32, d);
                    pack_tile<true>(4 + d, cb_q_sq, d);
                }
                tile_regs_release();
                q_bar_cb.pop_front(HEAD_DIM_TILES);
                q_f32_cb.push_back(HEAD_DIM_TILES);
                q_sq_cb.push_back(HEAD_DIM_TILES);
                q_f32_cb.wait_front(HEAD_DIM_TILES);
                q_sq_cb.wait_front(HEAD_DIM_TILES);

                // mu_raw = q_f32 @ mu_K^T (DST 0), var_raw = q_sq @ v_K^T (DST 1), finalize tau_raw -> DST 0.
                out_stats_cb.reserve_back(1);
                tile_regs_acquire();
                reconfig_data_format(cb_sum_k, cb_q_f32);
                matmul_init(cb_q_f32, cb_sum_k, 1);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    matmul_tiles(cb_q_f32, cb_sum_k, d, d, 0);
                }
                reconfig_data_format(cb_var_k, cb_q_sq);
                matmul_init(cb_q_sq, cb_var_k, 1);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    matmul_tiles(cb_q_sq, cb_var_k, d, d, 1);
                }
                finalize_tau_raw(0, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out_stats);
                pack_tile<true>(0, cb_out_stats, 0);
                tile_regs_release();
                out_stats_cb.push_back(1);
                q_f32_cb.pop_front(HEAD_DIM_TILES);
                q_sq_cb.pop_front(HEAD_DIM_TILES);
            } else {
                CircularBuffer proj_cb(cb_proj);
                CircularBuffer prod_sum_cb(cb_prod_sum);

                // Convert q_bar -> cb_q_f32.
                q_f32_cb.reserve_back(HEAD_DIM_TILES);
                tile_regs_acquire();
                reconfig_data_format_srca(cb_q_bar);
                copy_init(cb_q_bar);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    copy_tile(cb_q_bar, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_q_f32);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    pack_tile<true>(d, cb_q_f32, d);
                }
                tile_regs_release();
                q_bar_cb.pop_front(HEAD_DIM_TILES);
                q_f32_cb.push_back(HEAD_DIM_TILES);
                q_f32_cb.wait_front(HEAD_DIM_TILES);

                // proj = q_f32 @ Cov_K (1 x HEAD_DIM_TILES tiles).
                proj_cb.reserve_back(HEAD_DIM_TILES);
                tile_regs_acquire();
                reconfig_data_format(cb_m2_k, cb_q_f32);
                matmul_init(cb_q_f32, cb_m2_k, 0);
                for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                    for (uint32_t d1 = 0; d1 < HEAD_DIM_TILES; ++d1) {
                        matmul_tiles(cb_q_f32, cb_m2_k, d1, d1 * HEAD_DIM_TILES + d2, d2);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_proj);
                for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                    pack_tile<true>(d2, cb_proj, d2);
                }
                tile_regs_release();
                proj_cb.push_back(HEAD_DIM_TILES);
                proj_cb.wait_front(HEAD_DIM_TILES);

                // prod_sum = sum_d (proj[d] * q_f32[d]) (1 tile, row sum = q_i^T Cov_K q_i).
                prod_sum_cb.reserve_back(1);
                tile_regs_acquire();
                reconfig_data_format(cb_proj, cb_q_f32);
                mul_init(cb_proj, cb_q_f32, /*acc_to_dest=*/true);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    mul_tiles(cb_proj, cb_q_f32, d, d, 0);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_prod_sum);
                pack_tile<true>(0, cb_prod_sum, 0);
                tile_regs_release();
                prod_sum_cb.push_back(1);
                prod_sum_cb.wait_front(1);
                proj_cb.pop_front(HEAD_DIM_TILES);

                // mu_raw = q_f32 @ mu_K^T (DST 0), var_raw = prod_sum @ col_ones_f32 (DST 1), finalize tau_raw -> DST 0.
                out_stats_cb.reserve_back(1);
                tile_regs_acquire();
                reconfig_data_format(cb_sum_k, cb_q_f32);
                matmul_init(cb_q_f32, cb_sum_k, 1);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    matmul_tiles(cb_q_f32, cb_sum_k, d, d, 0);
                }
                reconfig_data_format(cb_col_ones_f32, cb_prod_sum);
                matmul_init(cb_prod_sum, cb_col_ones_f32, 0);
                matmul_tiles(cb_prod_sum, cb_col_ones_f32, 0, 0, 1);
                finalize_tau_raw(0, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out_stats);
                pack_tile<true>(0, cb_out_stats, 0);
                tile_regs_release();
                out_stats_cb.push_back(1);
                prod_sum_cb.pop_front(1);
                q_f32_cb.pop_front(HEAD_DIM_TILES);
            }
        }

        // Release per-head moment CBs.
        sum_k_cb.pop_front(HEAD_DIM_TILES);
        if constexpr (IS_EXACT == 0) {
            CircularBuffer(cb_var_k).pop_front(HEAD_DIM_TILES);
        } else {
            CircularBuffer(cb_m2_k).pop_front(M2_TILES);
        }
    }
}
