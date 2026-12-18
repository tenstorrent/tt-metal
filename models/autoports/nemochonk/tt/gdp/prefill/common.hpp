// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/bcast.h"
#include "api/compute/matmul.h"
#include "api/compute/reduce.h"
#include "api/compute/transpose.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"

using namespace ckernel;

#if defined(NEMO_ROUND_SOURCES) && defined(TRISC_MATH)
// As in ckernel_sfpu_conversions.h, round ties to even before the
// next unpack. FPU source registers retain 10 fraction bits.
inline void nearest_face() {
    for (uint32_t row = 0; row < 8; ++row) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(val);
        sfpi::vUInt odd = (bits >> 13) & 1;
        bits = (bits + 0x0fffU + odd) & 0xffffe000U;
        sfpi::dst_reg[0] = sfpi::as<sfpi::vFloat>(bits);
        sfpi::dst_reg++;
    }
}
#endif

ALWI void round_source([[maybe_unused]] uint32_t dst) {
#ifdef NEMO_ROUND_SOURCES
    binop_with_scalar_tile_init();
    MATH((_llk_math_eltwise_unary_sfpu_params_(nearest_face, dst, VectorMode::RC)));
#endif
}

ALWI void emit(uint32_t dest, uint32_t count, uint32_t first = 0) {
    tile_regs_commit();
    tile_regs_wait();
    pack_reconfig_data_format(dest);
    for (uint32_t i = 0; i < count; ++i) {
        pack_tile(first + i, dest);
    }
    tile_regs_release();
}

// Compute an inverse norm per row, summing across either 128 or 64 values.
template <bool rms, uint32_t squares, uint32_t statistic, uint32_t scaler>
ALWI void inverse_norm(uint32_t source, uint32_t first) {
    constexpr int count = rms ? 2 : 4;
    cb_reserve_back(squares, 1);
    tile_regs_acquire();
    reconfig_data_format(source, source);
    mul_init(source, source);
    for (uint32_t i = 0; i < count; ++i) {
        mul_tiles(source, source, first + i, first + i, i);
    }
    add_binary_tile_init();
    for (uint32_t i = 1; i < count; ++i) {
        add_binary_tile(0, i, 0);
    }
    emit(squares, 1);
    cb_push_back(squares, 1);
    cb_wait_front(squares, 1);
    cb_reserve_back(statistic, 1);
    reconfig_data_format(scaler, squares);
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(squares, scaler, statistic);
    tile_regs_acquire();
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(squares, scaler, 0, 0, 0);
    binop_with_scalar_tile_init();
    if constexpr (rms) {
        mul_unary_tile(0, 0x3c800000);  // 1/64
    }
    add_unary_tile(0, rms ? 0x3727c5ac : 0x358637bd);
    rsqrt_tile_init();
    rsqrt_tile(0);
    round_source(0);
    emit(statistic, 1);
    reduce_uninit(squares);
    cb_pop_front(squares, 1);
    cb_push_back(statistic, 1);
    cb_wait_front(statistic, 1);
}
