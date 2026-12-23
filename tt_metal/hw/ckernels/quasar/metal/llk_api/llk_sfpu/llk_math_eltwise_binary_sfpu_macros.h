// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <utility>

#include "llk_assert.h"
#include "llk_defs.h"
#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_math_eltwise_binary_sfpu_init.h"

// Quasar keeps the same macro surface as BH/WH.
//
// The forms that name no tile shape use DstTileShape::Recorded: Dest indices are sized by the stride the last math init
// recorded, so they name the tiles that copy_tile or an FPU op put there. The kernel reads the same stride through its
// own TILE_SHAPE default. A kernel written for 32x32 tiles only takes trisc::Tile32x32Only and keeps the 32x32 size.
// The bound check and the call size the Dest indices by the same shape.

namespace ckernel {

template <DstSync DST_SYNC, bool DST_ACCUM, trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Recorded>
inline __attribute__((always_inline)) void _sfpu_binary_check_(
    std::uint32_t dst_index_in0, std::uint32_t dst_index_in1, std::uint32_t dst_index_out, VectorMode vector_mode) {
    LLK_ASSERT(
        (dst_index_in0 < trisc::get_dest_max_tiles<DST_SYNC, DST_ACCUM, TILE_SHAPE>()),
        "dst_index_in0 exceeds max dest tiles");
    LLK_ASSERT(
        (dst_index_in1 < trisc::get_dest_max_tiles<DST_SYNC, DST_ACCUM, TILE_SHAPE>()),
        "dst_index_in1 exceeds max dest tiles");
    LLK_ASSERT(
        (dst_index_out < trisc::get_dest_max_tiles<DST_SYNC, DST_ACCUM, TILE_SHAPE>()),
        "dst_index_out exceeds max dest tiles");
    LLK_ASSERT(
        vector_mode == VectorMode::R || vector_mode == VectorMode::C || vector_mode == VectorMode::RC ||
            vector_mode == VectorMode::None || vector_mode == VectorMode::RC_custom,
        "Quasar binary SFPU supports vector modes R, C, RC, None, RC_custom");
}

// The form the Compute API calls directly (as on BH/WH), naming only the sync mode: the extra index checks of the
// column and scalar broadcast normalisations, which are written for 32x32 tiles. The Dest bound is the 16-bit one, the
// larger, so a valid index is never rejected.
template <DstSync DST_SYNC>
inline __attribute__((always_inline)) void _sfpu_binary_check_(
    std::uint32_t dst_index_in0, std::uint32_t dst_index_in1, std::uint32_t dst_index_out, VectorMode vector_mode) {
    _sfpu_binary_check_<DST_SYNC, false /*DST_ACCUM*/, trisc::DstTileShape::Tile32x32>(
        dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
}

// Check one binary SFPU call, then run it, both on the tile shape of the call: a kernel that takes
// trisc::Tile32x32Only turns DstTileShape::Recorded into DstTileShape::Tile32x32, see sfpu_kernel_dst_tile_shape.
template <
    DstSync DST_SYNC,
    bool DST_ACCUM,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Recorded,
    typename Callable,
    typename... Args>
inline __attribute__((always_inline)) void _sfpu_binary_call_(
    Callable&& sfpu_func,
    std::uint32_t dst_index_in0,
    std::uint32_t dst_index_in1,
    std::uint32_t dst_index_out,
    VectorMode vector_mode,
    Args&&... args) {
    constexpr trisc::DstTileShape tile_shape =
        ::sfpu_kernel_dst_tile_shape<TILE_SHAPE, Callable, std::uint32_t, std::uint32_t, std::uint32_t, Args...>;
    _sfpu_binary_check_<DST_SYNC, DST_ACCUM, tile_shape>(dst_index_in0, dst_index_in1, dst_index_out, vector_mode);
    ::_llk_math_eltwise_binary_sfpu_params_<tile_shape>(
        std::forward<Callable>(sfpu_func),
        dst_index_in0,
        dst_index_in1,
        dst_index_out,
        vector_mode,
        std::forward<Args>(args)...);
}

}  // namespace ckernel

// Strip the parentheses around the template-argument tuple passed to SFPU_BINARY_CALL.

#define _SFPU_BIN_EXPAND(...) __VA_ARGS__

// Templated functor in `ckernel::sfpu`.
#define SFPU_BINARY_CALL(DST_SYNC, DST_ACCUM, FN, TEMPLATES, DST_IN0, DST_IN1, DST_OUT, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_binary_call_<DST_SYNC, DST_ACCUM>(                                                   \
        ::ckernel::sfpu::FN<_SFPU_BIN_EXPAND TEMPLATES>, DST_IN0, DST_IN1, DST_OUT, VECTOR_MODE, ##__VA_ARGS__)

// Templated functor in `ckernel::sfpu` on a Dest tile shape named at compile time, whatever the math inits recorded.
#define SFPU_BINARY_CALL_TINY_TILE(                                                              \
    DST_SYNC, DST_ACCUM, TILE_SHAPE, FN, TEMPLATES, DST_IN0, DST_IN1, DST_OUT, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_binary_call_<DST_SYNC, DST_ACCUM, TILE_SHAPE>(                              \
        ::ckernel::sfpu::FN<_SFPU_BIN_EXPAND TEMPLATES, TILE_SHAPE>,                             \
        DST_IN0,                                                                                 \
        DST_IN1,                                                                                 \
        DST_OUT,                                                                                 \
        VECTOR_MODE,                                                                             \
        ##__VA_ARGS__)

// Non-templated functor in `ckernel::sfpu`.
#define SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC, DST_ACCUM, FN, DST_IN0, DST_IN1, DST_OUT, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_binary_call_<DST_SYNC, DST_ACCUM>(                                                         \
        ::ckernel::sfpu::FN, DST_IN0, DST_IN1, DST_OUT, VECTOR_MODE, ##__VA_ARGS__)

/*
 * Binary SFPU init macros (4 total)
 *
 * These mirror the unary/ternary SFPU_UNARY_INIT* macros and delegate to
 * `ckernel::llk_math_eltwise_binary_sfpu_init<SfpuType::OP>` (defined in
 * `llk_math_eltwise_binary_sfpu_init.h`). On Quasar that wrapper is itself
 * a thin shim around `_llk_math_eltwise_sfpu_init_()` that then invokes the
 * init callback (the `SfpuType` template parameter is unused on Quasar but
 * kept for API parity with BH/WH).
 *
 * SfpuType lives inside `::ckernel::` on Quasar (in llk_defs.h), so the
 * fully-qualified path is `::ckernel::SfpuType::OP`.
 */

/*
 * Bare init: no callback.
 *   SFPU_BINARY_INIT(add_fp32);
 */
#define SFPU_BINARY_INIT(OP) ::ckernel::llk_math_eltwise_binary_sfpu_init<::ckernel::SfpuType::OP>()

/*
 * Init with a non-templated callback.
 *   SFPU_BINARY_INIT_FN_NO_ARGS(lcm, sfpu::calculate_sfpu_lcm_init);
 */
#define SFPU_BINARY_INIT_FN_NO_ARGS(OP, INIT_FN) \
    ::ckernel::llk_math_eltwise_binary_sfpu_init<::ckernel::SfpuType::OP>(INIT_FN)

/*
 * Init with a templated callback.
 *   SFPU_BINARY_INIT_FN(mul_int32, sfpu::mul_int32_init, (APPROXIMATE));
 */
#define SFPU_BINARY_INIT_FN(OP, INIT_FN, TEMPLATES) \
    ::ckernel::llk_math_eltwise_binary_sfpu_init<::ckernel::SfpuType::OP>(INIT_FN<_SFPU_BIN_EXPAND TEMPLATES>)

/*
 * Init with a templated callback and extra runtime arguments.
 *   SFPU_BINARY_INIT_FN_ARGS(add_fp32, sfpu::add_init, (APPROX), scale);
 */
#define SFPU_BINARY_INIT_FN_ARGS(OP, INIT_FN, TEMPLATES, ...)              \
    ::ckernel::llk_math_eltwise_binary_sfpu_init<::ckernel::SfpuType::OP>( \
        INIT_FN<_SFPU_BIN_EXPAND TEMPLATES>, ##__VA_ARGS__)
