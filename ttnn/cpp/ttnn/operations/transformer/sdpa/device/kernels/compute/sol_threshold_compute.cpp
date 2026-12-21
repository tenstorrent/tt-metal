// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Sol-Attn threshold computation compute kernel.
//
// Runs in HiFi4 + FP32 DST full-sync (8 FP32 DST tiles). Supports both:
//   - IS_EXACT == 0 ("diag", Paper Eq. 15):
//       mu_K  = (1 / N_valid) * sum_j k_j
//       v_K   = relu((1 / N_valid) * sum_j k_j^2 - mu_K^2)
//       mu_raw[i]  = q_i . mu_K
//       var_raw[i] = (q_i^2) . v_K
//   - IS_EXACT == 1 ("exact", Paper Eq. 5):
//       mu_K  = (1 / N_valid) * sum_j k_j
//       Cov_K = (1 / N_valid) * sum_j k_j k_j^T - mu_K mu_K^T
//       mu_raw[i]  = q_i . mu_K
//       var_raw[i] = q_i^T Cov_K q_i
//
// Outputs (mu_raw, var_raw) FP32 tile pairs (values in col 0) to cb_out_stats for the writer to finalize
// tau_raw = mu_raw + tau * sqrt(max(var_raw, 0) + eps_raw).
//
// Compile-time args:
//   0 NUM_HEADS, 1 SHARD_BLOCK_TILES, 2 TOTAL_K_BLOCK_TILES, 3 HEAD_DIM_TILES,
//   4 RING_SIZE, 5 LOCAL_SEQ_LEN, 6 BLOCK_SIZE, 7 GRID_X, 8 GRID_Y,
//   9 IS_EXACT, 10 HAS_LOGICAL_N_TENSOR.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

namespace {

constexpr uint32_t cb_kc = 0;
constexpr uint32_t cb_q_bar = 1;
constexpr uint32_t cb_ones = 2;
constexpr uint32_t cb_inv_n = 3;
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

constexpr uint32_t KC_BATCH = 4;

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

    static_assert(HEAD_DIM_TILES <= 4, "HEAD_DIM_TILES must fit in 4 FP32 DST tiles (D <= 128)");

    constexpr uint32_t NUM_CORES = GRID_X * GRID_Y;
    const uint32_t core_index = static_cast<uint32_t>(get_absolute_logical_y()) * GRID_X + get_absolute_logical_x();
    const uint32_t head_start = core_index * NUM_HEADS / NUM_CORES;
    const uint32_t head_count = (core_index + 1) * NUM_HEADS / NUM_CORES - head_start;
    if (head_count == 0) {
        return;
    }

    // Start hardware with srcB = cb_ones (bf16), srcA = cb_kc (bf16 or bfp8_b), packer = cb_sum_k (fp32).
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_ones, cb_kc, cb_sum_k);

    CircularBuffer kc_cb(cb_kc);
    CircularBuffer q_bar_cb(cb_q_bar);
    CircularBuffer ones_cb(cb_ones);
    CircularBuffer inv_n_cb(cb_inv_n);
    CircularBuffer sum_k_cb(cb_sum_k);
    CircularBuffer q_f32_cb(cb_q_f32);
    CircularBuffer out_stats_cb(cb_out_stats);

    ones_cb.wait_front(1);
    inv_n_cb.wait_front(1);
    if constexpr (IS_EXACT == 0) {
        CircularBuffer(cb_ones_f32).wait_front(1);
    } else {
        CircularBuffer(cb_eye).wait_front(1);
        CircularBuffer(cb_eye_f32).wait_front(1);
        CircularBuffer(cb_col_ones_f32).wait_front(1);
    }

    constexpr uint32_t KC_SLOT_TILES = KC_BATCH * HEAD_DIM_TILES;
    constexpr uint32_t M2_TILES = HEAD_DIM_TILES * HEAD_DIM_TILES;

    for (uint32_t head = head_start; head < head_start + head_count; ++head) {
        // ---- Phase 1: stream kc[head] once to compute mu_K and second-moment accumulators.
        for (uint32_t t0 = 0; t0 < TOTAL_K_BLOCK_TILES; t0 += KC_BATCH) {
            const uint32_t rows = min_u(KC_BATCH, TOTAL_K_BLOCK_TILES - t0);
            const bool is_first = (t0 == 0);
            const bool is_last = (t0 + rows == TOTAL_K_BLOCK_TILES);

            kc_cb.wait_front(KC_SLOT_TILES);

            // 1a. Update sum_K (row 0 of cb_sum_k); on the last batch scale by inv_n_valid -> mu_K.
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
                reconfig_data_format_srca(cb_inv_n);
                copy_init(cb_inv_n);
                copy_tile(cb_inv_n, 0, 4);
                mul_binary_tile_init();
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    mul_binary_tile(d, 4, d);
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

            if constexpr (IS_EXACT == 0) {
                // 1b (diag): accumulate elementwise sum of kc^2 into cb_sum_k2.
                CircularBuffer sum_k2_cb(cb_sum_k2);
                sum_k2_cb.reserve_back(HEAD_DIM_TILES);
                tile_regs_acquire();
                if (!is_first) {
                    reconfig_data_format_srca(cb_sum_k2);
                    copy_init(cb_sum_k2);
                    for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                        copy_tile(cb_sum_k2, d, d);
                    }
                }
                reconfig_data_format_srca(cb_kc);
                copy_init(cb_kc);
                for (uint32_t r = 0; r < rows; ++r) {
                    if (is_first && r == 0) {
                        for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                            copy_tile(cb_kc, d, d);
                        }
                        mul_binary_tile_init();
                        for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                            mul_binary_tile(d, d, d);
                        }
                    } else {
                        for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                            copy_tile(cb_kc, r * HEAD_DIM_TILES + d, 4);
                            mul_binary_tile_init();
                            mul_binary_tile(4, 4, 4);
                            add_binary_tile_init();
                            add_binary_tile(d, 4, d);
                        }
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_sum_k2);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    pack_tile<true>(d, cb_sum_k2, d);
                }
                tile_regs_release();
                if (!is_first) {
                    sum_k2_cb.pop_front(HEAD_DIM_TILES);
                }
                sum_k2_cb.push_back(HEAD_DIM_TILES);
                sum_k2_cb.wait_front(HEAD_DIM_TILES);
            } else {
                // 1b (exact): transpose kc batch into cb_kc_t (bf16 = exact for bf16 and bfp8_b) via I @ kc^T.
                CircularBuffer kc_t_cb(cb_kc_t);
                CircularBuffer m2_k_cb(cb_m2_k);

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

                // 1c (exact): accumulate M2_K[d1, d2] += sum_r kc_t[r, d1] @ kc[r, d2]; scale by inv_n on last batch.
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
                        reconfig_data_format_srca(cb_inv_n);
                        copy_init(cb_inv_n);
                        copy_tile(cb_inv_n, 0, 4);
                        mul_binary_tile_init();
                        for (uint32_t d2 = 0; d2 < HEAD_DIM_TILES; ++d2) {
                            mul_binary_tile(d2, 4, d2);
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
            }

            kc_cb.pop_front(KC_SLOT_TILES);
        }

        // ---- Phase 2: finalize variance (diag) or covariance Cov_K = M2_K - mu_K^T @ mu_K (exact).
        if constexpr (IS_EXACT == 0) {
            CircularBuffer sum_k2_cb(cb_sum_k2);
            CircularBuffer var_k_cb(cb_var_k);

            var_k_cb.reserve_back(HEAD_DIM_TILES);
            tile_regs_acquire();
            reconfig_data_format(cb_sum_k2, cb_ones_f32);
            matmul_init(cb_ones_f32, cb_sum_k2, 0);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                matmul_tiles(cb_ones_f32, cb_sum_k2, 0, d, d);
            }
            reconfig_data_format_srca(cb_inv_n);
            copy_init(cb_inv_n);
            copy_tile(cb_inv_n, 0, 4);
            mul_binary_tile_init();
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                mul_binary_tile(d, 4, d);
            }
            reconfig_data_format_srca(cb_sum_k);
            copy_init(cb_sum_k);
            for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                copy_tile(cb_sum_k, d, 4);
                mul_binary_tile_init();
                mul_binary_tile(4, 4, 4);
                sub_binary_tile_init();
                sub_binary_tile(d, 4, d);
                relu_tile_init();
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
            CircularBuffer m2_k_cb(cb_m2_k);
            CircularBuffer mu_k_t_cb(cb_mu_k_t);

            // Transpose mu_K (row 0 -> col 0) via eye_f32 @ mu_K^T.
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

        // ---- Phase 3: per Q tile row, produce (mu_raw, var_raw) FP32 tiles for the writer.
        for (uint32_t qt = 0; qt < SHARD_BLOCK_TILES; ++qt) {
            q_bar_cb.wait_front(HEAD_DIM_TILES);

            if constexpr (IS_EXACT == 0) {
                CircularBuffer q_sq_cb(cb_q_sq);

                // Convert q_bar -> cb_q_f32 and q_bar^2 -> cb_q_sq (using DST 0..DHt-1).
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
                q_f32_cb.push_back(HEAD_DIM_TILES);

                q_sq_cb.reserve_back(HEAD_DIM_TILES);
                tile_regs_acquire();
                copy_init(cb_q_bar);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    copy_tile(cb_q_bar, d, d);
                }
                mul_binary_tile_init();
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    mul_binary_tile(d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_q_sq);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    pack_tile<true>(d, cb_q_sq, d);
                }
                tile_regs_release();
                q_bar_cb.pop_front(HEAD_DIM_TILES);
                q_sq_cb.push_back(HEAD_DIM_TILES);
                q_f32_cb.wait_front(HEAD_DIM_TILES);
                q_sq_cb.wait_front(HEAD_DIM_TILES);

                // mu_raw = q_f32 @ mu_K^T (DST 0), var_raw = q_sq @ v_K^T (DST 1).
                out_stats_cb.reserve_back(2);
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
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out_stats);
                pack_tile<true>(0, cb_out_stats, 0);
                pack_tile<true>(1, cb_out_stats, 1);
                tile_regs_release();
                out_stats_cb.push_back(2);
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
                reconfig_data_format_srca(cb_proj);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    copy_init(cb_proj);
                    copy_tile(cb_proj, d, d == 0 ? 0 : 1);
                    copy_init(cb_q_f32);
                    copy_tile(cb_q_f32, d, 2);
                    mul_binary_tile_init();
                    if (d == 0) {
                        mul_binary_tile(0, 2, 0);
                    } else {
                        mul_binary_tile(1, 2, 1);
                        add_binary_tile_init();
                        add_binary_tile(0, 1, 0);
                    }
                }
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_prod_sum);
                pack_tile<true>(0, cb_prod_sum, 0);
                tile_regs_release();
                prod_sum_cb.push_back(1);
                prod_sum_cb.wait_front(1);
                proj_cb.pop_front(HEAD_DIM_TILES);

                // mu_raw = q_f32 @ mu_K^T (DST 0), var_raw = prod_sum @ col_ones_f32 (DST 1).
                out_stats_cb.reserve_back(2);
                tile_regs_acquire();
                reconfig_data_format(cb_sum_k, cb_q_f32);
                matmul_init(cb_q_f32, cb_sum_k, 1);
                for (uint32_t d = 0; d < HEAD_DIM_TILES; ++d) {
                    matmul_tiles(cb_q_f32, cb_sum_k, d, d, 0);
                }
                reconfig_data_format(cb_col_ones_f32, cb_prod_sum);
                matmul_init(cb_prod_sum, cb_col_ones_f32, 0);
                matmul_tiles(cb_prod_sum, cb_col_ones_f32, 0, 0, 1);
                tile_regs_commit();
                tile_regs_wait();
                pack_reconfig_data_format(cb_out_stats);
                pack_tile<true>(0, cb_out_stats, 0);
                pack_tile<true>(1, cb_out_stats, 1);
                tile_regs_release();
                out_stats_cb.push_back(2);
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
