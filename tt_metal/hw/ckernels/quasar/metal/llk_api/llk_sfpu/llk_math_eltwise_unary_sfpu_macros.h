// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include <utility>

#include "llk_assert.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu.h"

// Quasar keeps the same macro surface as BH/WH.
//
// The forms that name no tile shape use DstTileShape::Recorded: a Dest index is sized by the stride the last math init
// recorded, so it names the tile that copy_tile or an FPU op put there, and RC covers that tile's faces. A kernel
// written for 32x32 tiles only takes trisc::Tile32x32Only and keeps the 32x32 size, or its caller names that shape.
// The bound check and the call size the Dest index by the same shape.

namespace ckernel {

template <DstSync DST_SYNC, bool DST_ACCUM, trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Recorded>
inline __attribute__((always_inline)) void _sfpu_check_(std::uint32_t dst_index, VectorMode vector_mode) {
    LLK_ASSERT(
        (dst_index < trisc::get_dest_max_tiles<DST_SYNC, DST_ACCUM, TILE_SHAPE>()), "dst_index exceeds max dest tiles");
    LLK_ASSERT(
        vector_mode == VectorMode::R || vector_mode == VectorMode::C || vector_mode == VectorMode::RC ||
            vector_mode == VectorMode::None || vector_mode == VectorMode::RC_custom,
        "Quasar SFPU supports vector modes R, C, RC, None, RC_custom");
}

// Check one unary SFPU call, then run it, both on the tile shape of the call: a kernel that takes trisc::Tile32x32Only
// turns DstTileShape::Recorded into DstTileShape::Tile32x32, see sfpu_kernel_dst_tile_shape.
template <
    DstSync DST_SYNC,
    bool DST_ACCUM,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Recorded,
    typename Callable,
    typename... Args>
inline __attribute__((always_inline)) void _sfpu_unary_call_(
    Callable&& sfpu_func, std::uint32_t dst_index, VectorMode vector_mode, Args&&... args) {
    constexpr trisc::DstTileShape tile_shape = ::sfpu_kernel_dst_tile_shape<TILE_SHAPE, Callable, Args...>;
    _sfpu_check_<DST_SYNC, DST_ACCUM, tile_shape>(dst_index, vector_mode);
    ::_llk_math_eltwise_unary_sfpu_params_<tile_shape>(
        std::forward<Callable>(sfpu_func), dst_index, vector_mode, std::forward<Args>(args)...);
}

}  // namespace ckernel

// Strip the parentheses around the template-argument tuple passed to SFPU_UNARY_CALL.

#define _SFPU_EXPAND(...) __VA_ARGS__

// Templated functor in `ckernel::sfpu`.
#define SFPU_UNARY_CALL(DST_SYNC, DST_ACCUM, FN, TEMPLATES, DST_IDX, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_unary_call_<DST_SYNC, DST_ACCUM>(                                 \
        ::ckernel::sfpu::FN<_SFPU_EXPAND TEMPLATES>, DST_IDX, VECTOR_MODE, ##__VA_ARGS__)

// Templated functor in `ckernel::sfpu` on a Dest tile shape named at compile time, whatever the math inits recorded.
#define SFPU_UNARY_CALL_TINY_TILE(DST_SYNC, DST_ACCUM, TILE_SHAPE, FN, TEMPLATES, DST_IDX, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_unary_call_<DST_SYNC, DST_ACCUM, TILE_SHAPE>(                                           \
        ::ckernel::sfpu::FN<_SFPU_EXPAND TEMPLATES>, DST_IDX, VECTOR_MODE, ##__VA_ARGS__)

// Non-templated functor in `ckernel::sfpu`.
#define SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC, DST_ACCUM, FN, DST_IDX, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_unary_call_<DST_SYNC, DST_ACCUM>(::ckernel::sfpu::FN, DST_IDX, VECTOR_MODE, ##__VA_ARGS__)

// Non-templated functor in `ckernel::sfpu` on a Dest tile shape named at compile time.
#define SFPU_UNARY_CALL_NO_TEMPLATE_ARGS_TINY_TILE(DST_SYNC, DST_ACCUM, TILE_SHAPE, FN, DST_IDX, VECTOR_MODE, ...) \
    ::ckernel::_sfpu_unary_call_<DST_SYNC, DST_ACCUM, TILE_SHAPE>(                                                 \
        ::ckernel::sfpu::FN, DST_IDX, VECTOR_MODE, ##__VA_ARGS__)

// Init macros take OP first, then the optional init callback and template args.

// Init with an optional non-templated init function.
//   SFPU_UNARY_INIT(abs);                                       // no init function
//   SFPU_UNARY_INIT(greater_than_zero, sfpu::init_zero_comp);  // non-templated init function
#define SFPU_UNARY_INIT_1(OP) ::ckernel::llk_math_eltwise_unary_sfpu_init<::ckernel::SfpuType::OP>()
#define SFPU_UNARY_INIT_2(OP, INIT_FN) ::ckernel::llk_math_eltwise_unary_sfpu_init<::ckernel::SfpuType::OP>(INIT_FN)
#define SFPU_UNARY_INIT_PICK(_1, _2, NAME, ...) NAME
#define SFPU_UNARY_INIT(...) \
    SFPU_UNARY_INIT_PICK(    \
        __VA_ARGS__, SFPU_UNARY_INIT_2, SFPU_UNARY_INIT_1, _ignore /* at least one argument */)(__VA_ARGS__)

// Init with a templated callback.
//   SFPU_UNARY_INIT_FN(erf, sfpu::erf_init, (APPROXIMATE));
//   SFPU_UNARY_INIT_FN(log, sfpu::log_init, (APPROX, fp32, FAST));
#define SFPU_UNARY_INIT_FN(OP, INIT_FN, TEMPLATES) \
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::ckernel::SfpuType::OP>(INIT_FN<_SFPU_EXPAND TEMPLATES>)

// Init with a templated callback and extra runtime arguments.
//   SFPU_UNARY_INIT_FN_ARGS(exponential, sfpu::exp_init, (APPROX), scale, clamp_neg);
#define SFPU_UNARY_INIT_FN_ARGS(OP, INIT_FN, TEMPLATES, ...) \
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::ckernel::SfpuType::OP>(INIT_FN<_SFPU_EXPAND TEMPLATES>, ##__VA_ARGS__)

#ifdef TRISC_PACK
// Quasar has no pack-thread SFPU. The Compute API's *_tile_pack / *_init_pack entry points keep one
// signature on every arch and reach these macros only on the pack thread (PACK(...)), so on Quasar
// the pack-thread forms reject the call instead of emitting SFPU code there.
namespace ckernel {
inline __attribute__((always_inline)) void _sfpu_unary_on_pack_thread_() {
    LLK_ASSERT(false, "Quasar has no pack-thread SFPU; use the math-thread entry point");
}
}  // namespace ckernel

#undef SFPU_UNARY_CALL
#undef SFPU_UNARY_CALL_TINY_TILE
#undef SFPU_UNARY_CALL_NO_TEMPLATE_ARGS
#undef SFPU_UNARY_CALL_NO_TEMPLATE_ARGS_TINY_TILE
#undef SFPU_UNARY_INIT
#undef SFPU_UNARY_INIT_FN
#undef SFPU_UNARY_INIT_FN_ARGS
#define SFPU_UNARY_CALL(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#define SFPU_UNARY_CALL_TINY_TILE(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#define SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#define SFPU_UNARY_CALL_NO_TEMPLATE_ARGS_TINY_TILE(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#define SFPU_UNARY_INIT(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#define SFPU_UNARY_INIT_FN(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#define SFPU_UNARY_INIT_FN_ARGS(...) ::ckernel::_sfpu_unary_on_pack_thread_()
#endif  // TRISC_PACK
