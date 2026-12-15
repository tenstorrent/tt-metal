// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/bcast.h"
#include "api/compute/reduce.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_q_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_k_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_qnw_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_knw_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_cos_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_sin_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_tmat_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_ss_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_ex2_id = get_compile_time_arg_val(10);
    constexpr uint32_t cb_inv_id = get_compile_time_arg_val(11);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(12);
    constexpr uint32_t cb_norm_id = get_compile_time_arg_val(13);
    constexpr uint32_t cb_rot_id = get_compile_time_arg_val(14);
    constexpr uint32_t cb_q_out_id = get_compile_time_arg_val(15);
    constexpr uint32_t cb_k_out_id = get_compile_time_arg_val(16);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(17);   // 4 (<= 4)
    constexpr uint32_t HAS_KV = get_compile_time_arg_val(18);    // 1 or 0
    constexpr uint32_t USE_ROPE = get_compile_time_arg_val(19);  // 1 or 0
    constexpr uint32_t cb_v_in_id = get_compile_time_arg_val(20);
    constexpr uint32_t cb_v_bfp8_id = get_compile_time_arg_val(21);
    constexpr uint32_t HAS_CACHE = get_compile_time_arg_val(22); // 1 = pack K/V to BFP8_B for NCRISC cache update
    constexpr uint32_t U_batch = get_compile_time_arg_val(23);   // users per core (1 or 2)

    CircularBuffer cb_q_in(cb_q_in_id);
    CircularBuffer cb_qnw(cb_qnw_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);
    CircularBuffer cb_ss(cb_ss_id);
    CircularBuffer cb_ex2(cb_ex2_id);
    CircularBuffer cb_inv(cb_inv_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_q_out(cb_q_out_id);

    compute_kernel_hw_startup(cb_q_in_id, cb_q_in_id, cb_ss_id);

    constexpr uint32_t U = HAS_KV ? 2 : 1;

    cb_scaler.wait_front(1);
    cb_eps.wait_front(1);
    cb_qnw.wait_front(D_tiles);
    if constexpr (HAS_KV) {
        CircularBuffer(cb_knw_id).wait_front(D_tiles);
    }
    if constexpr (USE_ROPE) {
        CircularBuffer(cb_tmat_id).wait_front(1);
    }

    for (uint32_t ub = 0; ub < U_batch; ++ub) {
        cb_q_in.wait_front(D_tiles);
        if constexpr (HAS_KV) {
            CircularBuffer cb_k_in(cb_k_in_id);
            cb_k_in.wait_front(D_tiles);
            if constexpr (HAS_CACHE) {
                // Pack V (BF16 -> BFP8_B) FIRST so NCRISC writes all 16 V cache tiles 100% overlapped with Q+K RMSNorm+RoPE!
                CircularBuffer cb_v_in(cb_v_in_id);
                CircularBuffer cb_v_bfp8(cb_v_bfp8_id);
                cb_v_in.wait_front(D_tiles);
                cb_v_bfp8.reserve_back(D_tiles);
                pack_reconfig_data_format(cb_v_bfp8_id);
                copy_init(cb_v_in_id);
                tile_regs_acquire();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    copy_tile(cb_v_in_id, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile(d, cb_v_bfp8_id);
                }
                tile_regs_release();
                cb_v_bfp8.push_back(D_tiles);
                cb_v_in.pop_front(D_tiles);
                pack_reconfig_data_format(cb_ss_id);
            }
        }

        // Stage 1: sum x^2 across D_tiles for Q (tile 0) and optionally K (tile 1)
        cb_ss.reserve_back(U);
        tile_regs_acquire();
        mul_init(cb_q_in_id, cb_q_in_id);
        for (uint32_t d = 0; d < D_tiles; ++d) {
            mul_tiles(cb_q_in_id, cb_q_in_id, d, d, 0);
        }
        if constexpr (HAS_KV) {
            mul_init(cb_k_in_id, cb_k_in_id);
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles(cb_k_in_id, cb_k_in_id, d, d, 1);
            }
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t u = 0; u < U; ++u) {
            pack_tile<true>(u, cb_ss_id, u);
        }
        tile_regs_release();
        cb_ss.push_back(U);

        // Stage 2: REDUCE_ROW for Q (and K)
        cb_ss.wait_front(U);
        cb_ex2.reserve_back(U);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, cb_ex2_id);
        tile_regs_acquire();
        for (uint32_t u = 0; u < U; ++u) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, u, 0, u);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t u = 0; u < U; ++u) {
            pack_tile<true>(u, cb_ex2_id, u);
        }
        tile_regs_release();
        reduce_uninit(cb_ss_id);
        cb_ex2.push_back(U);
        cb_ss.pop_front(U);

        // Stage 3: add(eps) + rsqrt
        cb_ex2.wait_front(U);
        cb_inv.reserve_back(U);
        add_init(cb_ex2_id, cb_eps_id);
        rsqrt_tile_init<false>();
        tile_regs_acquire();
        for (uint32_t u = 0; u < U; ++u) {
            add_tiles(cb_ex2_id, cb_eps_id, u, 0, u);
            rsqrt_tile<false>(u);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t u = 0; u < U; ++u) {
            pack_tile<true>(u, cb_inv_id, u);
        }
        tile_regs_release();
        cb_inv.push_back(U);
        cb_ex2.pop_front(U);

        // Stage 4: x * inv_rms -> cb_tmp (0..D_tiles-1 = Q, D_tiles..2*D_tiles-1 = K)
        cb_inv.wait_front(U);
        cb_tmp.reserve_back(U * D_tiles);
        mul_bcast_cols_init(cb_q_in_id, cb_inv_id);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            mul_tiles_bcast_cols(cb_q_in_id, cb_inv_id, d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            pack_tile<true>(d, cb_tmp_id, d);
        }
        tile_regs_release();

        if constexpr (HAS_KV) {
            mul_bcast_cols_init(cb_k_in_id, cb_inv_id);
            tile_regs_acquire();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles_bcast_cols(cb_k_in_id, cb_inv_id, d, 1, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                pack_tile<true>(d, cb_tmp_id, D_tiles + d);
            }
            tile_regs_release();
        }
        cb_tmp.push_back(U * D_tiles);
        cb_inv.pop_front(U);
        cb_q_in.pop_front(D_tiles);
        if constexpr (HAS_KV) {
            CircularBuffer(cb_k_in_id).pop_front(D_tiles);
        }

        // Stage 5: cb_tmp * weight
        cb_tmp.wait_front(U * D_tiles);
        if constexpr (!USE_ROPE) {
            // Pack directly into sharded output CB(s)!
            cb_q_out.reserve_back(D_tiles);
            mul_bcast_rows_init(cb_tmp_id, cb_qnw_id);
            tile_regs_acquire();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles_bcast_rows(cb_tmp_id, cb_qnw_id, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                pack_tile(d, cb_q_out_id);
            }
            tile_regs_release();
            cb_q_out.push_back(D_tiles);

            if constexpr (HAS_KV) {
                CircularBuffer cb_k_out(cb_k_out_id);
                cb_k_out.reserve_back(D_tiles);
                mul_bcast_rows_init(cb_tmp_id, cb_knw_id);
                tile_regs_acquire();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    mul_tiles_bcast_rows(cb_tmp_id, cb_knw_id, D_tiles + d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile(d, cb_k_out_id);
                }
                tile_regs_release();
                cb_k_out.push_back(D_tiles);
            }
            cb_tmp.pop_front(U * D_tiles);
        } else {
            CircularBuffer cb_norm(cb_norm_id);
            CircularBuffer cb_rot(cb_rot_id);
            CircularBuffer cb_cos(cb_cos_id);
            CircularBuffer cb_sin(cb_sin_id);

            cb_norm.reserve_back(U * D_tiles);
            mul_bcast_rows_init(cb_tmp_id, cb_qnw_id);
            tile_regs_acquire();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles_bcast_rows(cb_tmp_id, cb_qnw_id, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                pack_tile<true>(d, cb_norm_id, d);
            }
            tile_regs_release();

            if constexpr (HAS_KV) {
                mul_bcast_rows_init(cb_tmp_id, cb_knw_id);
                tile_regs_acquire();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    mul_tiles_bcast_rows(cb_tmp_id, cb_knw_id, D_tiles + d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile<true>(d, cb_norm_id, D_tiles + d);
                }
                tile_regs_release();
            }
            cb_norm.push_back(U * D_tiles);
            cb_tmp.pop_front(U * D_tiles);

            // Stage 6: rot = norm @ trans_mat
            cb_norm.wait_front(U * D_tiles);
            cb_rot.reserve_back(U * D_tiles);
            matmul_init(cb_norm_id, cb_tmat_id);
            for (uint32_t u = 0; u < U; ++u) {
                tile_regs_acquire();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    matmul_tiles(cb_norm_id, cb_tmat_id, u * D_tiles + d, 0, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile<true>(d, cb_rot_id, u * D_tiles + d);
                }
                tile_regs_release();
            }
            cb_rot.push_back(U * D_tiles);

            // Stage 7: norm * cos + rot * sin -> pack K FIRST (so NCRISC writes K overlapped with Q!), then Q!
            cb_cos.wait_front(D_tiles);
            cb_sin.wait_front(D_tiles);
            cb_rot.wait_front(U * D_tiles);

            if constexpr (HAS_KV) {
                CircularBuffer cb_k_out(cb_k_out_id);
                cb_k_out.reserve_back(D_tiles);
                if constexpr (HAS_CACHE) {
                    pack_reconfig_data_format(cb_k_out_id);
                }
                tile_regs_acquire();
                mul_init(cb_norm_id, cb_cos_id);
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    mul_tiles(cb_norm_id, cb_cos_id, D_tiles + d, d, d);
                }
                mul_init(cb_rot_id, cb_sin_id);
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    mul_tiles(cb_rot_id, cb_sin_id, D_tiles + d, d, d);
                }
                tile_regs_commit();
                tile_regs_wait();
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile(d, cb_k_out_id);
                }
                tile_regs_release();
                cb_k_out.push_back(D_tiles);
                if constexpr (HAS_CACHE) {
                    pack_reconfig_data_format(cb_q_out_id);
                }
            }

            cb_q_out.reserve_back(D_tiles);
            tile_regs_acquire();
            mul_init(cb_norm_id, cb_cos_id);
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles(cb_norm_id, cb_cos_id, d, d, d);
            }
            mul_init(cb_rot_id, cb_sin_id);
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles(cb_rot_id, cb_sin_id, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                pack_tile(d, cb_q_out_id);
            }
            tile_regs_release();
            cb_q_out.push_back(D_tiles);

            cb_rot.pop_front(U * D_tiles);
            cb_norm.pop_front(U * D_tiles);
            cb_cos.pop_front(D_tiles);
            cb_sin.pop_front(D_tiles);
        }
    }

    if constexpr (USE_ROPE) {
        CircularBuffer(cb_tmat_id).pop_front(1);
    }
    cb_qnw.pop_front(D_tiles);
    if constexpr (HAS_KV) {
        CircularBuffer(cb_knw_id).pop_front(D_tiles);
    }
    cb_scaler.pop_front(1);
    cb_eps.pop_front(1);
}
