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
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    const uint32_t unit_count = get_arg_val<uint32_t>(0);

    constexpr uint32_t cb_k_in_id = get_compile_time_arg_val(0);
    constexpr uint32_t cb_v_in_id = get_compile_time_arg_val(1);
    constexpr uint32_t cb_knw_id = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scaler_id = get_compile_time_arg_val(3);
    constexpr uint32_t cb_eps_id = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ss_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_ex2_id = get_compile_time_arg_val(6);
    constexpr uint32_t cb_inv_id = get_compile_time_arg_val(7);
    constexpr uint32_t cb_tmp_id = get_compile_time_arg_val(8);
    constexpr uint32_t cb_k_out_id = get_compile_time_arg_val(9);
    constexpr uint32_t cb_v_out_id = get_compile_time_arg_val(10);
    constexpr uint32_t D_tiles = get_compile_time_arg_val(11);  // 4

    CircularBuffer cb_k_in(cb_k_in_id);
    CircularBuffer cb_v_in(cb_v_in_id);
    CircularBuffer cb_knw(cb_knw_id);
    CircularBuffer cb_scaler(cb_scaler_id);
    CircularBuffer cb_eps(cb_eps_id);
    CircularBuffer cb_ss(cb_ss_id);
    CircularBuffer cb_ex2(cb_ex2_id);
    CircularBuffer cb_inv(cb_inv_id);
    CircularBuffer cb_tmp(cb_tmp_id);
    CircularBuffer cb_k_out(cb_k_out_id);
    CircularBuffer cb_v_out(cb_v_out_id);

    compute_kernel_hw_startup(cb_k_in_id, cb_k_in_id, cb_ss_id);

    cb_scaler.wait_front(1);
    cb_eps.wait_front(1);
    cb_knw.wait_front(D_tiles);

    for (uint32_t u = 0; u < unit_count; ++u) {
        // 1. Copy V directly to cb_v_out (auto-quantizes BF16 -> BFP8 when cb_v_out is Bfp8_b!)
        cb_v_in.wait_front(D_tiles);
        cb_v_out.reserve_back(D_tiles);
        copy_init(cb_v_in_id);
        pack_reconfig_data_format(cb_v_out_id);
        for (uint32_t d0 = 0; d0 < D_tiles; d0 += 4) {
            const uint32_t nd = (D_tiles - d0 < 4) ? (D_tiles - d0) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < nd; ++j) {
                copy_tile(cb_v_in_id, d0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nd; ++j) {
                pack_tile<true>(j, cb_v_out_id, d0 + j);
            }
            tile_regs_release();
        }
        cb_v_out.push_back(D_tiles);
        cb_v_in.pop_front(D_tiles);

        // 2. K RMSNorm: sum(k^2) -> reduce_row * (1/hd) -> rsqrt(+eps) -> k * inv * knw -> cb_k_out (BFP8!)
        cb_k_in.wait_front(D_tiles);
        pack_reconfig_data_format(cb_ss_id);

        cb_ss.reserve_back(1);
        mul_init(cb_k_in_id, cb_k_in_id);
        tile_regs_acquire();
        for (uint32_t d = 0; d < D_tiles; ++d) {
            mul_tiles(cb_k_in_id, cb_k_in_id, d, d, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ss_id);
        tile_regs_release();
        cb_ss.push_back(1);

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

        cb_inv.wait_front(1);
        cb_tmp.reserve_back(D_tiles);
        mul_bcast_cols_init(cb_k_in_id, cb_inv_id);
        for (uint32_t d0 = 0; d0 < D_tiles; d0 += 4) {
            const uint32_t nd = (D_tiles - d0 < 4) ? (D_tiles - d0) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < nd; ++j) {
                mul_tiles_bcast_cols(cb_k_in_id, cb_inv_id, d0 + j, 0, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nd; ++j) {
                pack_tile<true>(j, cb_tmp_id, d0 + j);
            }
            tile_regs_release();
        }
        cb_tmp.push_back(D_tiles);
        cb_inv.pop_front(1);
        cb_k_in.pop_front(D_tiles);

        cb_tmp.wait_front(D_tiles);
        cb_k_out.reserve_back(D_tiles);
        mul_bcast_rows_init(cb_tmp_id, cb_knw_id);
        pack_reconfig_data_format(cb_k_out_id);
        for (uint32_t d0 = 0; d0 < D_tiles; d0 += 4) {
            const uint32_t nd = (D_tiles - d0 < 4) ? (D_tiles - d0) : 4;
            tile_regs_acquire();
            for (uint32_t j = 0; j < nd; ++j) {
                mul_tiles_bcast_rows(cb_tmp_id, cb_knw_id, d0 + j, d0 + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < nd; ++j) {
                pack_tile<true>(j, cb_k_out_id, d0 + j);
            }
            tile_regs_release();
        }
        cb_k_out.push_back(D_tiles);
        cb_tmp.pop_front(D_tiles);
    }

    cb_knw.pop_front(D_tiles);
    cb_scaler.pop_front(1);
    cb_eps.pop_front(1);
}
