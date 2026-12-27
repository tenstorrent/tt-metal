// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"

#ifdef TRISC_MATH
namespace ckernel::sfpu {
#if TP_SUM == 2
template <int rows>
inline void cascade_rank_sum() {
#pragma GCC unroll 4
    for (int row = 0; row < rows; ++row) {
        // Four consecutive FP32 destination tiles, in TP rank order.
        // Keep each addition in that order, including the final residual.
        sfpi::vFloat sum = sfpi::dst_reg[0];
        const sfpi::vFloat b = sfpi::dst_reg[32];
        const sfpi::vFloat c = sfpi::dst_reg[64];
        const sfpi::vFloat d = sfpi::dst_reg[96];
        sum += b;
        sum += c;
        sum += d;
        sfpi::dst_reg[0] = sum;
        sfpi::dst_reg++;
    }
}
#endif

// Blackhole packs FP32 ties away from zero. Apply the LLK's IEEE conversion
// before narrowing, including for exactly halfway residual sums.
template <int N>
inline void cascade_residual_rne() {
#pragma GCC unroll 0
    for (int i = 0; i < N; ++i) {
        sfpi::dst_reg[0] = float32_to_bf16_rne(sfpi::dst_reg[0]);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

#if TP_SUM
static_assert(BATCH_SIZE <= 16);
// Each face vector pair spans four rows with both column parities.
constexpr int tp_vectors = 2 * ((BATCH_SIZE + 3) / 4);
#endif

inline void collective_add() {
#if TP_SUM
    add_binary_tile<ckernel::DstRoundingMode::Default, true, tp_vectors>(0, 1, 0, VectorMode::R);
#else
    add_binary_tile(0, 1, 0);
#endif
}

// Fixed rank order on all chips, optionally keep the residual stream in FP32.
inline void collective_sum(uint32_t core) {
    if (core >= 84) {
        return;
    }
    cb_wait_front(34, 4);
    cb_wait_front(35, 1);
    tile_regs_acquire();
#if defined(FP32_INPUT) || defined(BFP8_DOWN) || defined(TP_FP32)
    reconfig_data_format_srca(34);
#endif
    copy_init(34);
    copy_tile(34, 0, 0);
    add_binary_tile_init();
#if TP_SUM == 2
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(34, i, i);
    }
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_rank_sum, (tp_vectors), 0, VectorMode::R));
#else
    for (uint32_t i = 1; i < 4; ++i) {
        copy_tile(34, i, 1);
        collective_add();
    }
#endif
#if defined(FP32_INPUT) || defined(TP_FP32)
    reconfig_data_format_srca(35);
    copy_init(35);
#endif
    copy_tile(35, 0, 1);
    collective_add();
#ifdef FP32_OUTPUT
    constexpr uint32_t result = 52;
#else
    constexpr uint32_t result = 6;
#if BATCH_SIZE == 32
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, cascade_residual_rne, (8), 0, VectorMode::RC));
#else
    MATH(SFPU_UNARY_CALL(
        DST_SYNC_MODE, DST_ACCUM_MODE, cascade_residual_rne, (2 * ((BATCH_SIZE + 3) / 4)), 0, VectorMode::R));
#endif
#endif
    tile_regs_commit();
    cb_reserve_back(result, 1);
    tile_regs_wait();
    pack_reconfig_data_format(result);
    pack_tile(0, result);
    cb_push_back(result, 1);
    tile_regs_release();
    cb_pop_front(35, 1);
    cb_pop_front(34, 4);
}
