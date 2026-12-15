// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Custom Blackhole kernel: 110-Core Decoder Fused Add + RMSNorm Compute (TRISC)
// Optimizations:
//   1. Fused Pass 4+5: nx = (sum * rstd) * w in FP32 DST via hardware mul_reuse_dest_tiles<DEST_TO_SRCA>
//      (eliminates cb_xn L1 roundtrip & 5 packs/unpacks + higher FP32 precision!).
//   2. Batches up to 4 slots simultaneously in FP32 DST[0..3] (BPC=5 -> 1x4 + 1x1 = 2 iterations vs 5!),
//      cutting FPU inits and tile_regs_acquire/release syncs 2.5x!
//   3. Zero cb_xout double-packing: NCRISC reads updated sum = x + h directly from cb_sum via tiny cb_x_done sync!

#include <cstdint>
#define REDUCE_OP PoolType::SUM
#define REDUCE_DIM ReduceDim::REDUCE_SCALAR
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/pack.h"

FORCE_INLINE void mul_reuse_dest_init(uint32_t icb) {
    UNPACK((llk_unpack_A_init<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(false, false, icb)));
    MATH((llk_math_eltwise_binary_init<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, 0)));
}

FORCE_INLINE void mul_reuse_dest(uint32_t icb, uint32_t itile, uint32_t idst) {
    UNPACK((llk_unpack_A<BroadcastType::NONE, true, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, itile)));
    MATH((llk_math_eltwise_binary<EltwiseBinaryType::ELWMUL, BroadcastType::NONE, DST_ACCUM_MODE, MATH_FIDELITY, EltwiseBinaryReuseDestType::DEST_TO_SRCA>(icb, icb, idst, true)));
}

void kernel_main() {
    constexpr uint32_t eps_bits = get_compile_time_arg_val(0);
    constexpr uint32_t WRITE_X  = get_compile_time_arg_val(1);
    constexpr uint32_t BPC      = get_compile_time_arg_val(2);

    constexpr uint32_t cb_x      = 0;  // BPC tiles
    constexpr uint32_t cb_h      = 1;  // BPC tiles
    constexpr uint32_t cb_w      = 2;  // 1 tile
    constexpr uint32_t cb_scaler = 3;  // 1 tile
    constexpr uint32_t cb_sum    = 4;  // BPC tiles (NCRISC reads directly for x_out!)
    constexpr uint32_t cb_sq     = 5;  // 4 tiles
    constexpr uint32_t cb_rstd   = 6;  // 4 tiles
    constexpr uint32_t cb_x_done = 16; // BPC tiny 32B sync tokens
    constexpr uint32_t cb_nx     = 17; // BPC tiles

    compute_kernel_hw_startup(cb_x, cb_h, cb_sum);
    cb_wait_front(cb_scaler, 1);

    // Process in chunks of up to 4 tiles (e.g. BPC=5 -> n=4 then n=1; BPC=4 -> single n=4!)
    cb_reserve_back(cb_sum, BPC);
    for (uint32_t bi = 0; bi < BPC; bi += 4u) {
        uint32_t n = (BPC - bi >= 4u) ? 4u : (BPC - bi);

        cb_wait_front(cb_x, n);
        cb_wait_front(cb_h, n);

        // 1. sum[0..n-1] = x + h -> cb_sum[bi..bi+n-1] (single pack!)
        if constexpr (WRITE_X != 0) {
            cb_reserve_back(cb_x_done, n);
        }
        add_init(cb_x, cb_h);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) add_tiles(cb_x, cb_h, k, k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) pack_tile<true>(k, cb_sum, bi + k);
        tile_regs_release();
        cb_pop_front(cb_x, n);
        cb_pop_front(cb_h, n);
        if constexpr (WRITE_X != 0) {
            cb_push_back(cb_x_done, n);
        }
    }
    cb_push_back(cb_sum, BPC);
    cb_wait_front(cb_sum, BPC);
    cb_wait_front(cb_w, 1);

    for (uint32_t bi = 0; bi < BPC; bi += 4u) {
        uint32_t n = (BPC - bi >= 4u) ? 4u : (BPC - bi);

        // 2. sq[0..n-1] = sum * sum
        cb_reserve_back(cb_sq, n);
        mul_init(cb_sum, cb_sum);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) mul_tiles(cb_sum, cb_sum, bi + k, bi + k, k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_sq);
        tile_regs_release();
        cb_push_back(cb_sq, n);

        // 3. rstd[0..n-1] = rsqrt(mean(sq) + eps)
        cb_wait_front(cb_sq, n);
        cb_reserve_back(cb_rstd, n);
        reduce_init<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, cb_rstd);
        tile_regs_acquire();
        for (uint32_t k = 0; k < n; ++k) {
            reduce_tile<PoolType::SUM, ReduceDim::REDUCE_SCALAR, true>(cb_sq, cb_scaler, k, 0, k);
        }
        binop_with_scalar_tile_init();
        for (uint32_t k = 0; k < n; ++k) add_unary_tile(k, eps_bits);
        rsqrt_tile_init();
        for (uint32_t k = 0; k < n; ++k) rsqrt_tile(k);
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_rstd);
        tile_regs_release();
        reduce_uninit();
        cb_pop_front(cb_sq, n);
        cb_push_back(cb_rstd, n);

        // 4+5 FUSED: nx = (sum * rstd) * w in FP32 DST (ZERO cb_xn!)
        cb_wait_front(cb_rstd, n);
        cb_reserve_back(cb_nx, n);
        tile_regs_acquire();
        mul_bcast_scalar_init(cb_sum, cb_rstd);
        for (uint32_t k = 0; k < n; ++k) {
            mul_tiles_bcast_scalar(cb_sum, cb_rstd, bi + k, k, k);
        }
        mul_reuse_dest_init(cb_w);
        for (uint32_t k = 0; k < n; ++k) {
            mul_reuse_dest(cb_w, 0, k);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t k = 0; k < n; ++k) pack_tile(k, cb_nx);
        tile_regs_release();
        cb_pop_front(cb_rstd, n);
        cb_push_back(cb_nx, n);
    }

    cb_pop_front(cb_sum, BPC);
    cb_pop_front(cb_w, 1);
    cb_pop_front(cb_scaler, 1);
}
