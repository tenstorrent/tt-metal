// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Based on GPT-OSS's flat-vector RMSNorm. Mix three streams before the norm,
// then consume the four rank-ordered partials and update each stream.
#include <cstdint>

#include "api/compute/bcast.h"
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/debug/kernel_profiler.hpp"

// SFPU ops on the scalar statistic in element (0, 0) of DST: first rows of faces 0 / 1 only (as the gate|up stream's
// row ops), not the whole tile.
constexpr uint32_t kScalarIters = 1;
template <int OP>
ALWI void scalar_op(uint32_t idst, uint32_t s) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_binop_with_scalar,
        (APPROX, OP, kScalarIters, DST_ACCUM_MODE),
        idst,
        VectorMode::R,
        s));
}
ALWI void rsqrt_scalar(uint32_t idst) {
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_rsqrt,
        (APPROX, kScalarIters, DST_ACCUM_MODE, false),
        idst,
        VectorMode::R));
}

void kernel_main() {
    constexpr uint32_t cb_res = 3, cb_recv = 4, cb_gamma = 5, cb_scaler = 6;
    constexpr uint32_t cb_res_out = 7, cb_sq = 8, cb_rs = 9, cb_x = 10, cb_y = 11;
    constexpr uint32_t tiles = 3, slots = 4;
    constexpr uint32_t inv_n = 0x39aaaaab, eps = 0x3727c5ac;
    compute_kernel_hw_startup(cb_res, cb_res, cb_res_out);
    cb_wait_front(cb_res, 9);
    cb_reserve_back(cb_res_out, 3);
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        copy_init(cb_res);
        for (uint32_t j = 0; j < 3; ++j) {
            copy_tile(cb_res, j * tiles + t, j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 3; ++j) {
            mul_unary_tile(j, get_arg_val<uint32_t>(j));
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(0, 2, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_res_out);
        tile_regs_release();
    }
    cb_push_back(cb_res_out, 3);
    // 2. y = residual' * gamma (FPU, FP32, packed to cb_y) and the per-position sum over the tiles of residual'^2
    //    (FPU squares of the BF16-rounded residual, summed in DST by the SFPU, packed to cb_sq).
    cb_wait_front(cb_res_out, tiles);
    cb_wait_front(cb_gamma, tiles);
    {
        DeviceZoneScopedN("BND_C2_SQ");
        tile_regs_acquire();
#ifdef NEMO_FP32_IN
        reconfig_data_format(cb_res_out, cb_gamma);
#endif
        mul_init(cb_res_out, cb_gamma);
        for (uint32_t t = 0; t < tiles; ++t) {
            mul_tiles(cb_res_out, cb_gamma, t, t, t);
        }
        tile_regs_commit();
        cb_reserve_back(cb_y, tiles);
        tile_regs_wait();
        pack_reconfig_data_format(cb_y);
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile(t, cb_y);
        }
        tile_regs_release();
        cb_push_back(cb_y, tiles);

        tile_regs_acquire();
        mul_init(cb_res_out, cb_res_out);
        for (uint32_t t = 0; t < tiles; ++t) {
            mul_tiles(cb_res_out, cb_res_out, t, t, t);
        }
        add_binary_tile_init();
        for (uint32_t t = 1; t < tiles; ++t) {
            add_binary_tile(0, t, 0);
        }
        tile_regs_commit();
        cb_reserve_back(cb_sq, 1);
        tile_regs_wait();
        pack_tile(0, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, 1);
    }
    cb_pop_front(cb_gamma, tiles);

    // 3. rs = rsqrt(sum / hidden + eps): FPU scalar reduce, SFPU scalar ops.
    cb_wait_front(cb_sq, 1);
    cb_wait_front(cb_scaler, 1);
    {
        DeviceZoneScopedN("BND_C3_RS");
        compute_kernel_hw_startup(cb_sq, cb_scaler, cb_rs);
        tile_regs_acquire();
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_sq, cb_scaler, cb_rs);
        reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(cb_sq, cb_scaler, 0, 0, 0);
        reduce_uninit(cb_sq);
        binop_with_scalar_tile_init();
        scalar_op<MUL_UNARY>(0, inv_n);
        scalar_op<ADD_UNARY>(0, eps);
        rsqrt_tile_init();
        rsqrt_scalar(0);
        tile_regs_commit();
        cb_reserve_back(cb_rs, 1);
        tile_regs_wait();
        pack_tile(0, cb_rs);
        tile_regs_release();
        cb_push_back(cb_rs, 1);
    }
    cb_pop_front(cb_sq, 1);

    // 4. x = y * rs (FPU scalar broadcast).
    cb_wait_front(cb_rs, 1);
    cb_wait_front(cb_y, tiles);
    cb_reserve_back(cb_x, tiles);
    {
        DeviceZoneScopedN("BND_C4_X");
        compute_kernel_hw_startup(cb_y, cb_rs, cb_x);
        tile_regs_acquire();
        mul_bcast_scalar_init(cb_y, cb_rs);
        for (uint32_t t = 0; t < tiles; ++t) {
            mul_tiles_bcast_scalar(cb_y, cb_rs, t, 0, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(cb_x);
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile(t, cb_x);
        }
        tile_regs_release();
    }
    cb_push_back(cb_x, tiles);
    cb_pop_front(cb_y, tiles);
    cb_pop_front(cb_rs, 1);

    cb_pop_front(cb_res_out, tiles);
#ifdef MOE
    constexpr uint32_t stride = 4;
    cb_wait_front(cb_recv, slots * stride);
    // Each rank contributes a zero-padded 768-vector in its final page.
    compute_kernel_hw_startup(cb_recv, cb_recv, 17);
    tile_regs_acquire();
    copy_init(cb_recv);
    for (uint32_t r = 0; r < 4; ++r) {
        copy_tile(cb_recv, 4 * r + 3, r);
    }
    add_binary_tile_init();
    add_binary_tile(0, 1, 0);
    add_binary_tile(2, 3, 2);
    add_binary_tile(0, 2, 0);
    tile_regs_commit();
    cb_reserve_back(17, 1);
    tile_regs_wait();
    pack_reconfig_data_format(17);
    pack_tile(0, 17);
    tile_regs_release();
    cb_push_back(17, 1);
    cb_wait_front(17, 1);
    tile_regs_acquire();
    mul_init(17, 17);
    mul_tiles(17, 17, 0, 0, 0);
    tile_regs_commit();
    cb_reserve_back(8, 1);
    tile_regs_wait();
    pack_reconfig_data_format(8);
    pack_tile(0, 8);
    tile_regs_release();
    cb_push_back(8, 1);
    cb_wait_front(8, 1);
    compute_kernel_hw_startup(8, 6, 9);
    tile_regs_acquire();
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(8, 6, 9);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR>(8, 6, 0, 0, 0);
    reduce_uninit(8);
    binop_with_scalar_tile_init();
    scalar_op<MUL_UNARY>(0, 0x3aaaaaab);
    scalar_op<ADD_UNARY>(0, eps);
    rsqrt_tile_init();
    rsqrt_scalar(0);
    tile_regs_commit();
    cb_reserve_back(9, 1);
    tile_regs_wait();
    pack_tile(0, 9);
    tile_regs_release();
    cb_push_back(9, 1);
    cb_pop_front(8, 1);
    cb_wait_front(9, 1);
    cb_wait_front(16, 1);
    compute_kernel_hw_startup(17, 9, 15);
    tile_regs_acquire();
    mul_bcast_scalar_init(17, 9);
    mul_tiles_bcast_scalar(17, 9, 0, 0, 0);
    copy_init(16);
    copy_tile(16, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    tile_regs_commit();
    cb_reserve_back(15, 1);
    tile_regs_wait();
    pack_reconfig_data_format(15);
    pack_tile(0, 15);
    tile_regs_release();
    cb_push_back(15, 1);
    cb_pop_front(9, 1);
    cb_pop_front(16, 1);
    cb_pop_front(17, 1);
    cb_wait_front(14, 3);
#else
    constexpr uint32_t stride = tiles;
    cb_wait_front(cb_recv, slots * stride);
#endif
    cb_pop_front(cb_scaler, 1);
    compute_kernel_hw_startup(cb_recv, cb_res, 13);
    cb_reserve_back(12, 9);
    cb_reserve_back(13, tiles);
    for (uint32_t t = 0; t < tiles; ++t) {
        tile_regs_acquire();
        copy_init(cb_recv);
        for (uint32_t r = 0; r < slots; ++r) {
            copy_tile(cb_recv, r * stride + t, r);
        }
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
        add_binary_tile(2, 3, 2);
        add_binary_tile(0, 2, 0);
#ifdef MOE
        copy_init(14);
        copy_tile(14, t, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 13);
        tile_regs_release();
    }
    cb_push_back(13, tiles);
    cb_wait_front(13, tiles);
#ifdef NEMO_FP32_OUT
    pack_reconfig_data_format(12);
#endif
    for (uint32_t j = 0; j < 3; ++j) {
        tile_regs_acquire();
#ifdef NEMO_FP32_IN
        reconfig_data_format_srca(cb_res);
#endif
        copy_init(cb_res);
        for (uint32_t t = 0; t < tiles; ++t) {
            copy_tile(cb_res, j * tiles + t, t);
        }
        binop_with_scalar_tile_init();
        for (uint32_t t = 0; t < tiles; ++t) {
            mul_unary_tile(t, get_arg_val<uint32_t>(3 + j));
        }
        for (uint32_t t = 0; t < tiles; ++t) {
#ifdef NEMO_FP32_IN
            if (t == 0) {
                reconfig_data_format_srca(13);
            }
#endif
            copy_init(13);
            copy_tile(13, t, 3);
            binop_with_scalar_tile_init();
            mul_unary_tile(3, get_arg_val<uint32_t>(6 + j));
            add_binary_tile_init();
            add_binary_tile(t, 3, t);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t t = 0; t < tiles; ++t) {
            pack_tile(t, 12);
        }
        tile_regs_release();
    }
    cb_push_back(12, 9);
    cb_pop_front(13, tiles);
    cb_pop_front(cb_res, 9);
    cb_pop_front(cb_recv, slots * stride);
#ifdef MOE
    cb_pop_front(14, 3);
#endif
}
