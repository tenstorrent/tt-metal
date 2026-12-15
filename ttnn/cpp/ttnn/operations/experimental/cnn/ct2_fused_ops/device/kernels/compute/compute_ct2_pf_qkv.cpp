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

// Multi-unit (D_tiles <= 4) prefill compute kernel supporting B_enc <= 16:
//   kind == 0 (Q): RMSNorm (+ RoPE if USE_ROPE) -> cb_out_bf16
//   kind == 1 (K): RMSNorm (+ RoPE if USE_ROPE) -> cb_out_bf16 AND (if HAS_CACHE) hardware-packed cb_out_cache
//   kind == 2 (V): passthrough BF16 -> cb_out_bf16 AND (if HAS_CACHE) hardware-packed cb_out_cache
void kernel_main() {
    const uint32_t unit_start = get_arg_val<uint32_t>(0);
    const uint32_t unit_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t cb_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_nw_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_cos_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sin_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_tmat_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_ss_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_ex2_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_inv_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(10);
    constexpr uint32_t cb_norm_id = get_compile_time_arg_val(11);
    constexpr uint32_t cb_rot_id = get_compile_time_arg_val(12);
    constexpr uint32_t cb_out_bf16_id = get_compile_time_arg_val(13);
    constexpr uint32_t cb_out_cache_id = get_compile_time_arg_val(14);
    constexpr uint32_t B_enc = get_compile_time_arg_val(15);
    constexpr uint32_t H = get_compile_time_arg_val(16);
    constexpr uint32_t KV = get_compile_time_arg_val(17);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(18);
    constexpr uint32_t USE_ROPE = get_compile_time_arg_val(19);
    constexpr uint32_t HAS_CACHE = get_compile_time_arg_val(20);

    CircularBuffer cb_in(cb_in_id);
    CircularBuffer cb_nw(cb_nw_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);
    CircularBuffer cb_ss(cb_ss_id);
    CircularBuffer cb_ex2(cb_ex2_id);
    CircularBuffer cb_inv(cb_inv_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_norm(cb_norm_id);
    CircularBuffer cb_rot(cb_rot_id);
    CircularBuffer cb_cos(cb_cos_id);
    CircularBuffer cb_sin(cb_sin_id);
    CircularBuffer cb_tmat(cb_tmat_id);
    CircularBuffer cb_out_bf16(cb_out_bf16_id);
    CircularBuffer cb_out_cache(cb_out_cache_id);

    compute_kernel_hw_startup(cb_in_id, cb_in_id, cb_out_bf16_id);

    constexpr uint32_t q_units = B_enc * H;
    constexpr uint32_t kv_units = B_enc * KV;
    bool consts_ready = false;

    for (uint32_t u = unit_start; u < unit_start + unit_count; ++u) {
        const uint32_t kind = (u < q_units) ? 0u : ((u < q_units + kv_units) ? 1u : 2u);

        if (kind == 2) {
            cb_in.wait_front(D_tiles);
            cb_out_bf16.reserve_back(D_tiles);
            if constexpr (HAS_CACHE != 0) {
                cb_out_cache.reserve_back(D_tiles);
            }
            copy_init(cb_in_id);
            tile_regs_acquire();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                copy_tile(cb_in_id, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                pack_tile(d, cb_out_bf16_id);
            }
            if constexpr (HAS_CACHE != 0) {
                pack_reconfig_data_format(cb_out_cache_id);
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile(d, cb_out_cache_id);
                }
                if (u + 1 < unit_start + unit_count) {
                    pack_reconfig_data_format(cb_out_bf16_id);
                }
            }
            tile_regs_release();
            cb_out_bf16.push_back(D_tiles);
            if constexpr (HAS_CACHE != 0) {
                cb_out_cache.push_back(D_tiles);
            }
            cb_in.pop_front(D_tiles);
            continue;
        }

        if (!consts_ready) {
            cb_scaler.wait_front(1);
            cb_eps.wait_front(1);
            if constexpr (USE_ROPE != 0) {
                cb_tmat.wait_front(1);
                cb_cos.wait_front(D_tiles);
                cb_sin.wait_front(D_tiles);
            }
            consts_ready = true;
        }
        cb_in.wait_front(D_tiles);

        // Stage 1: sum x^2 -> cb_ss
        cb_ss.reserve_back(1);
        mul_init(cb_in_id, cb_in_id);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            mul_tiles(cb_in_id, cb_in_id, d, d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ss_id);
        tile_regs_release();
        cb_ss.push_back(1);

        // Stage 2: REDUCE_ROW -> cb_ex2
        cb_ss.wait_front(1);
        cb_ex2.reserve_back(1);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, cb_ex2_id);
        tile_regs_acquire();
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW, true>(cb_ss_id, cb_scaler_id, 0, 0, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ex2_id);
        tile_regs_release();
        reduce_uninit(cb_ss_id);
        cb_ex2.push_back(1);
        cb_ss.pop_front(1);

        // Stage 3: add(eps) + rsqrt -> cb_inv
        cb_ex2.wait_front(1);
        cb_inv.reserve_back(1);
        add_init(cb_ex2_id, cb_eps_id);
        rsqrt_tile_init<false>();
        tile_regs_acquire();
        add_tiles(cb_ex2_id, cb_eps_id, 0, 0, 0);
        rsqrt_tile<false>(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_inv_id);
        tile_regs_release();
        cb_inv.push_back(1);
        cb_ex2.pop_front(1);

        // Stage 4: in * inv_rms -> cb_tmp
        cb_inv.wait_front(1);
        cb_tmp.reserve_back(D_tiles);
        mul_bcast_cols_init(cb_in_id, cb_inv_id);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            mul_tiles_bcast_cols(cb_in_id, cb_inv_id, d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            pack_tile(d, cb_tmp_id);
        }
        tile_regs_release();
        cb_tmp.push_back(D_tiles);
        cb_inv.pop_front(1);
        cb_in.pop_front(D_tiles);

        // Stage 5: cb_tmp * nw
        cb_nw.wait_front(D_tiles);
        cb_tmp.wait_front(D_tiles);
        if constexpr (USE_ROPE == 0) {
            cb_out_bf16.reserve_back(D_tiles);
            mul_bcast_rows_init(cb_tmp_id, cb_nw_id);
            tile_regs_acquire();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                mul_tiles_bcast_rows(cb_tmp_id, cb_nw_id, d, d, d);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < D_tiles; ++d) {
                pack_tile(d, cb_out_bf16_id);
            }
            tile_regs_release();
            cb_out_bf16.push_back(D_tiles);
            cb_tmp.pop_front(D_tiles);
            cb_nw.pop_front(D_tiles);
            continue;
        }

        cb_norm.reserve_back(D_tiles);
        mul_bcast_rows_init(cb_tmp_id, cb_nw_id);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            mul_tiles_bcast_rows(cb_tmp_id, cb_nw_id, d, d, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            pack_tile(d, cb_norm_id);
        }
        tile_regs_release();
        cb_norm.push_back(D_tiles);
        cb_tmp.pop_front(D_tiles);
        cb_nw.pop_front(D_tiles);

        // Stage 6: rot = norm @ trans_mat -> cb_rot
        cb_norm.wait_front(D_tiles);
        cb_rot.reserve_back(D_tiles);
        matmul_init(cb_norm_id, cb_tmat_id);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            matmul_tiles(cb_norm_id, cb_tmat_id, d, 0, d);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            pack_tile(d, cb_rot_id);
        }
        tile_regs_release();
        cb_rot.push_back(D_tiles);

        // Stage 7: norm * cos + rot * sin -> cb_out_bf16 (+ cb_out_cache if kind == 1 && HAS_CACHE!)
        cb_rot.wait_front(D_tiles);
        cb_out_bf16.reserve_back(D_tiles);
        if constexpr (HAS_CACHE != 0) {
            if (kind == 1) {
                cb_out_cache.reserve_back(D_tiles);
            }
        }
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
            pack_tile(d, cb_out_bf16_id);
        }
        if constexpr (HAS_CACHE != 0) {
            if (kind == 1) {
                pack_reconfig_data_format(cb_out_cache_id);
                for (uint32_t d = 0; d < D_tiles; ++d) {
                    pack_tile(d, cb_out_cache_id);
                }
                if (u + 1 < unit_start + unit_count) {
                    pack_reconfig_data_format(cb_out_bf16_id);
                }
            }
        }
        tile_regs_release();
        cb_out_bf16.push_back(D_tiles);
        if constexpr (HAS_CACHE != 0) {
            if (kind == 1) {
                cb_out_cache.push_back(D_tiles);
            }
        }
        cb_rot.pop_front(D_tiles);
        cb_norm.pop_front(D_tiles);
    }

    if (consts_ready) {
        if constexpr (USE_ROPE != 0) {
            cb_tmat.pop_front(1);
            cb_cos.pop_front(D_tiles);
            cb_sin.pop_front(D_tiles);
        }
        cb_scaler.pop_front(1);
        cb_eps.pop_front(1);
    }
}
