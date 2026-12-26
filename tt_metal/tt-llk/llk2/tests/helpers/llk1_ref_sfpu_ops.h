// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 SFPU function calls for the LLK1-only variants of the OP-SFPU-* tests (CONTRACT.md §6, ops
// ranked 24-52). Companion of llk1_ref_sfpu.h (include that first). Every function below is the expansion of one
// tt-metal compute API call (tt_metal/hw/inc/api/compute/**) with APPROX = false (the Exact form, D-08) and
// DST_ACCUM_MODE = is_fp32_dest_acc_en, unless the name says otherwise (the *_approx forms reproduce Qwen's
// approx = true call sites for the LLK1-vs-golden error envelope only):
//
//   unary_init<TFn>() / unary<TFn>(idst, vm, p0, p1, p2)   <fn>_tile_init + <fn>_tile (math thread)
//   unary_pack_init<TFn>() / unary_pack<TFn>(...)           silu_tile_init_pack/silu_tile_pack, sigmoid_tile_*_pack
//   binary_op_init<TFn, TCmp>() / binary_op<TFn, TCmp>(...)   <fn>_binary_tile, binary_max/min(_int32/_uint32)_tile,
//                                                         <cmp>_binary_tile, <cmp>_int_tile<fmt>, sub_int_tile<fmt>
//
// FN numbering is shared with the test sources (sources/llk2_sfpu_unary_test.cpp, llk2_sfpu_binary_test.cpp) and the
// Python enum llk2_sfpu_common.Fn.

#pragma once

#include <cstdint>

#include "llk1_ref_sfpu.h"

#ifndef DST_ACCUM_MODE
#define DST_ACCUM_MODE is_fp32_dest_acc_en
#endif

#if defined(LLK_TRISC_MATH) || defined(LLK_TRISC_PACK)
#include "llk_sfpu/ckernel_sfpu_sigmoid.h"
#include "llk_sfpu/ckernel_sfpu_silu.h"
#endif
#ifdef LLK_TRISC_MATH
#include "llk_sfpu/ckernel_sfpu_abs.h"
#include "llk_sfpu/ckernel_sfpu_binary_comp.h"
#include "llk_sfpu/ckernel_sfpu_binary_max_min.h"
#include "llk_sfpu/ckernel_sfpu_binop_with_unary.h"
#include "llk_sfpu/ckernel_sfpu_fill.h"
#include "llk_sfpu/ckernel_sfpu_negative.h"
#include "llk_sfpu/ckernel_sfpu_recip.h"
#include "llk_sfpu/ckernel_sfpu_rounding_ops.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt.h"
#include "llk_sfpu/ckernel_sfpu_softplus.h"
#include "llk_sfpu/ckernel_sfpu_square.h"
#include "llk_sfpu/ckernel_sfpu_sub_int.h"
#include "llk_sfpu/ckernel_sfpu_unary_max_min.h"
#endif

// Function ids (unary source).
#define FN_RSQRT      0
#define FN_EXP        1
#define FN_SIGMOID    2
#define FN_RECIP      3
#define FN_SILU       4
#define FN_FILL       5
#define FN_SOFTPLUS   6
#define FN_ROUND      7
#define FN_SQUARE     8
#define FN_NEGATIVE   9
#define FN_ABS        10
#define FN_MUL_SCALAR 11
#define FN_ADD_SCALAR 12
#define FN_SUB_SCALAR 13
#define FN_MAX_SCALAR 14
#define FN_MIN_SCALAR 15
#define FN_EXP_APPROX 16 // exp_tile<true> (Qwen sampling.cpp): LLK1 only, envelope reference

// Function ids (binary source).
#define BFN_ADD     0
#define BFN_SUB     1
#define BFN_MUL     2
#define BFN_MAX     3
#define BFN_MIN     4
#define BFN_COMPARE 5

namespace llk1_ref
{

inline constexpr bool sfpu_is_int = sfpu_format == DataFormat::Int32 || sfpu_format == DataFormat::UInt32 || sfpu_format == DataFormat::UInt16;

// ---------------------------------------------------------------------------------------------------------------
// Unary (one Dest tile in place). TMode: ROUND 0 floor 1 ceil 2 trunc 3 round(decimals = p0).
// ---------------------------------------------------------------------------------------------------------------

template <std::uint32_t TFn, std::uint32_t TMode = 0, std::uint32_t TScale = 0x3F800000u>
inline void unary_init()
{
#ifdef LLK_TRISC_MATH
    using namespace ckernel;
    if constexpr (TFn == FN_RSQRT)
    {
        SFPU_UNARY_INIT_FN(rsqrt, sfpu::rsqrt_init, (false)); // rsqrt_tile_init
    }
    else if constexpr (TFn == FN_EXP)
    {
        // exp_tile_init<false, scale, ClampToNegative>
        llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(ckernel::sfpu::exp_init<false, TScale, true, is_fp32_dest_acc_en>);
    }
    else if constexpr (TFn == FN_EXP_APPROX)
    {
        // exp_tile_init<true> (Qwen sampling.cpp)
        llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(ckernel::sfpu::exp_init<true, 0x3F800000u, true, is_fp32_dest_acc_en>);
    }
    else if constexpr (TFn == FN_SIGMOID)
    {
        SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false)); // sigmoid_tile_init<false>
    }
    else if constexpr (TFn == FN_RECIP)
    {
        SFPU_UNARY_INIT_FN(reciprocal, sfpu::recip_init, (false, is_fp32_dest_acc_en)); // recip_tile_init<>
    }
    else if constexpr (TFn == FN_SILU)
    {
        SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)); // silu_tile_init
    }
    else if constexpr (TFn == FN_FILL)
    {
        SFPU_UNARY_INIT(fill); // fill_tile_init
    }
    else if constexpr (TFn == FN_SOFTPLUS)
    {
        SFPU_UNARY_INIT(softplus); // softplus_tile_init
    }
    else if constexpr (TFn == FN_ROUND || TFn == FN_MUL_SCALAR || TFn == FN_ADD_SCALAR || TFn == FN_SUB_SCALAR)
    {
        SFPU_UNARY_INIT(unused); // rounding_op_tile_init / binop_with_scalar_tile_init
    }
    else if constexpr (TFn == FN_SQUARE)
    {
        SFPU_UNARY_INIT(square);
    }
    else if constexpr (TFn == FN_NEGATIVE)
    {
        SFPU_UNARY_INIT(negative);
    }
    else if constexpr (TFn == FN_ABS)
    {
        SFPU_UNARY_INIT(abs);
    }
    else if constexpr (TFn == FN_MAX_SCALAR || TFn == FN_MIN_SCALAR)
    {
        constexpr bool is_max = TFn == FN_MAX_SCALAR;
        if constexpr (sfpu_format == DataFormat::Int32 || sfpu_format == DataFormat::UInt32)
        {
            constexpr bool is_uint = sfpu_format == DataFormat::UInt32;
            if constexpr (is_max)
            {
                SFPU_UNARY_INIT_FN(unary_max_int32, sfpu::unary_max_min_int32_init, (true, is_uint));
            }
            else
            {
                SFPU_UNARY_INIT_FN(unary_min_int32, sfpu::unary_max_min_int32_init, (false, is_uint));
            }
        }
        else if constexpr (is_max)
        {
            SFPU_UNARY_INIT_FN(unary_max, sfpu::unary_max_min_init, (true));
        }
        else
        {
            SFPU_UNARY_INIT_FN(unary_min, sfpu::unary_max_min_init, (false));
        }
    }
#endif
}

template <std::uint32_t TFn, std::uint32_t TMode = 0>
inline void unary(std::uint32_t idst, VectorMode vm, std::uint32_t p0, std::uint32_t p1, std::uint32_t p2)
{
#ifdef LLK_TRISC_MATH
    using namespace ckernel;
    constexpr bool fp32 = is_fp32_dest_acc_en;
    if constexpr (TFn == FN_RSQRT)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_rsqrt, (false, 8, fp32, false), idst, vm); // rsqrt_tile<Default>(idst, vm)
    }
    else if constexpr (TFn == FN_EXP)
    {
        // exp_tile<false, scale_en>(idst, vm, scale_bf16): scale_en when a scale is given
        if (p0 == 0x3F800000u)
        {
            SFPU_UNARY_CALL(sync, fp32, calculate_exponential, (false, fp32, false, 8, true), idst, vm, p_sfpu::kCONST_1_FP16B);
        }
        else
        {
            SFPU_UNARY_CALL(sync, fp32, calculate_exponential, (false, fp32, true, 8, true), idst, vm, p0 >> 16);
        }
    }
    else if constexpr (TFn == FN_EXP_APPROX)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_exponential, (true, fp32, false, 8, true), idst, vm, p_sfpu::kCONST_1_FP16B);
    }
    else if constexpr (TFn == FN_SIGMOID)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_sigmoid, (false, fp32, 8), idst, vm); // sigmoid_tile<vm, false>
    }
    else if constexpr (TFn == FN_RECIP)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_reciprocal, (false, fp32, 8), idst, vm); // recip_tile<>(idst, vm)
    }
    else if constexpr (TFn == FN_SILU)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_silu, (fp32, 8), idst, VectorMode::RC); // silu_tile
    }
    else if constexpr (TFn == FN_FILL)
    {
        if constexpr (sfpu_is_int)
        {
            // fill_tile_int<fmt>(idst, value)
            constexpr InstrModLoadStore mode = sfpu_format == DataFormat::UInt16 ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_fill_int_, (false, mode, 8), idst, VectorMode::RC, p0);
        }
        else
        {
            // fill_tile_bitcast(idst, fp32 bits) (fill_pad's float path)
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_fill_bitcast_, (false, 8), idst, VectorMode::RC, p0);
        }
    }
    else if constexpr (TFn == FN_SOFTPLUS)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_softplus, (false, fp32), idst, VectorMode::RC, p0, p1, p2);
    }
    else if constexpr (TFn == FN_ROUND)
    {
        if constexpr (TMode == 0)
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_floor_, (false, 8), idst, VectorMode::RC);
        }
        else if constexpr (TMode == 1)
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_ceil_, (false, 8), idst, VectorMode::RC);
        }
        else if constexpr (TMode == 2)
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_trunc_, (false, 8), idst, VectorMode::RC);
        }
        else
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_round_, (false, 8), idst, VectorMode::RC, static_cast<std::int32_t>(p0));
        }
    }
    else if constexpr (TFn == FN_SQUARE)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_square, (false, fp32, 8), idst, vm);
    }
    else if constexpr (TFn == FN_NEGATIVE)
    {
        if constexpr (sfpu_format == DataFormat::Int32)
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_negative_int_, (false, 8), idst, VectorMode::RC); // negative_tile_int32
        }
        else
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, _calculate_negative_, (false, 8), idst, VectorMode::RC); // negative_tile
        }
    }
    else if constexpr (TFn == FN_ABS)
    {
        if constexpr (sfpu_format == DataFormat::Int32)
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, calculate_abs_int32, (false), idst, VectorMode::RC); // abs_tile_int32
        }
        else if constexpr (ckernel::sfpu::abs_bf16_whole_tile && !DST_ACCUM_MODE)
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, calculate_abs, (false, 32, DST_ACCUM_MODE), idst, VectorMode::None); // abs_tile
        }
        else
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, calculate_abs, (false, 8, DST_ACCUM_MODE), idst, VectorMode::RC); // abs_tile
        }
    }
    else if constexpr (TFn == FN_MUL_SCALAR || TFn == FN_ADD_SCALAR || TFn == FN_SUB_SCALAR)
    {
        // mul_unary_tile / add_unary_tile / sub_unary_tile(idst, fp32 bits, vm)
        constexpr int op = TFn == FN_ADD_SCALAR ? 0 : TFn == FN_SUB_SCALAR ? 1 : 2;
        SFPU_UNARY_CALL(sync, fp32, calculate_binop_with_scalar, (false, op, 8, fp32), idst, vm, p0);
    }
    else if constexpr (TFn == FN_MAX_SCALAR || TFn == FN_MIN_SCALAR)
    {
        constexpr bool is_max = TFn == FN_MAX_SCALAR;
        if constexpr (sfpu_format == DataFormat::Int32 || sfpu_format == DataFormat::UInt32)
        {
            constexpr bool is_uint = sfpu_format == DataFormat::UInt32;
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, calculate_unary_max_min_int32, (is_max, is_uint, false), idst, VectorMode::RC, p0);
        }
        else
        {
            SFPU_UNARY_CALL(sync, DST_ACCUM_MODE, calculate_unary_max_min, (is_max, false), idst, VectorMode::RC, p0);
        }
    }
#endif
    (void)idst;
    (void)vm;
    (void)p0;
    (void)p1;
    (void)p2;
}

/// Pack-thread forms (silu_tile_pack<fp32>, sigmoid_tile_pack<vm, false>): init once, call after tile_regs_wait.
template <std::uint32_t TFn>
inline void unary_pack_init()
{
#ifdef LLK_TRISC_PACK
    using namespace ckernel;
    if constexpr (TFn == FN_SILU)
    {
        SFPU_UNARY_INIT_FN(silu, sfpu::silu_init, (false)); // silu_tile_init_pack
    }
    else if constexpr (TFn == FN_SIGMOID)
    {
        SFPU_UNARY_INIT_FN(sigmoid, sfpu::sigmoid_init, (false)); // sigmoid_tile_init_pack<false>
    }
#endif
}

template <std::uint32_t TFn>
inline void unary_pack(std::uint32_t idst, VectorMode vm)
{
#ifdef LLK_TRISC_PACK
    using namespace ckernel;
    constexpr bool fp32 = is_fp32_dest_acc_en;
    if constexpr (TFn == FN_SILU)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_silu, (fp32, 8), idst, VectorMode::RC);
    }
    else if constexpr (TFn == FN_SIGMOID)
    {
        SFPU_UNARY_CALL(sync, fp32, calculate_sigmoid, (false, fp32, 8), idst, vm);
    }
#endif
    (void)idst;
    (void)vm;
}

// ---------------------------------------------------------------------------------------------------------------
// Binary (two Dest tiles, odst = idst0). TCmp for BFN_COMPARE: 0 eq 1 ne 2 lt 3 gt 4 le 5 ge.
// ---------------------------------------------------------------------------------------------------------------

#ifdef LLK_TRISC_MATH
template <std::uint32_t TCmp>
inline constexpr SfpuType cmp_type = TCmp == 0   ? SfpuType::eq
                                     : TCmp == 1 ? SfpuType::ne
                                     : TCmp == 2 ? SfpuType::lt
                                     : TCmp == 3 ? SfpuType::gt
                                     : TCmp == 4 ? SfpuType::le
                                                 : SfpuType::ge;
#endif

template <std::uint32_t TFn, std::uint32_t TCmp = 0>
inline void binary_op_init()
{
#ifdef LLK_TRISC_MATH
    using namespace ckernel;
    if constexpr (TFn == BFN_ADD)
    {
        if constexpr (sfpu_is_int)
        {
            SFPU_BINARY_INIT(unused); // add_int_tile_init
        }
        else
        {
            SFPU_BINARY_INIT_FN(unused, sfpu::sfpu_binary_init, (false, BinaryOp::ADD));
        }
    }
    else if constexpr (TFn == BFN_SUB)
    {
        if constexpr (sfpu_is_int)
        {
            SFPU_BINARY_INIT(unused); // sub_int_tile_init
        }
        else
        {
            SFPU_BINARY_INIT_FN(unused, sfpu::sfpu_binary_init, (false, BinaryOp::SUB));
        }
    }
    else if constexpr (TFn == BFN_MUL)
    {
        SFPU_BINARY_INIT_FN(unused, sfpu::sfpu_binary_init, (false, BinaryOp::MUL));
    }
    else if constexpr (TFn == BFN_MAX || TFn == BFN_MIN)
    {
        constexpr bool is_max = TFn == BFN_MAX;
        if constexpr (sfpu_format == DataFormat::Int32 || sfpu_format == DataFormat::UInt32)
        {
            constexpr bool is_uint = sfpu_format == DataFormat::UInt32;
            if constexpr (is_max)
            {
                SFPU_BINARY_INIT_FN(max_int32, sfpu::binary_max_min_int32_init, (true, is_uint));
            }
            else
            {
                SFPU_BINARY_INIT_FN(min_int32, sfpu::binary_max_min_int32_init, (false, is_uint));
            }
        }
        else if constexpr (is_max)
        {
            SFPU_BINARY_INIT_FN(max, sfpu::binary_max_min_init, (true));
        }
        else
        {
            SFPU_BINARY_INIT_FN(min, sfpu::binary_max_min_init, (false));
        }
    }
    else if constexpr (TFn == BFN_COMPARE)
    {
        if constexpr (sfpu_is_int)
        {
            if constexpr (TCmp == 0)
            {
                SFPU_BINARY_INIT(eq_int);
            }
            else if constexpr (TCmp == 1)
            {
                SFPU_BINARY_INIT(ne_int);
            }
            else if constexpr (TCmp == 2)
            {
                SFPU_BINARY_INIT(lt_int);
            }
            else if constexpr (TCmp == 3)
            {
                SFPU_BINARY_INIT(gt_int);
            }
            else if constexpr (TCmp == 4)
            {
                SFPU_BINARY_INIT(le_int);
            }
            else
            {
                SFPU_BINARY_INIT(ge_int);
            }
        }
        else
        {
            llk_math_eltwise_binary_sfpu_init<cmp_type<TCmp>>(); // <cmp>_binary_tile_init = SFPU_BINARY_INIT(<cmp>)
        }
    }
#endif
}

template <std::uint32_t TFn, std::uint32_t TCmp = 0>
inline void binary_op(std::uint32_t in0, std::uint32_t in1, std::uint32_t out)
{
#ifdef LLK_TRISC_MATH
    using namespace ckernel;
    constexpr bool fp32                = is_fp32_dest_acc_en;
    constexpr InstrModLoadStore intmod = sfpu_format == DataFormat::UInt16 ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
    if constexpr (TFn == BFN_ADD)
    {
        if constexpr (sfpu_is_int)
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, _add_int_, (false, 8, intmod, false), in0, in1, out, VectorMode::RC); // add_int_tile<fmt>
        }
        else
        {
            SFPU_BINARY_CALL(sync, fp32, calculate_sfpu_binary, (false, BinaryOp::ADD, 8, fp32, DstRoundingMode::Default), in0, in1, out, VectorMode::RC);
        }
    }
    else if constexpr (TFn == BFN_SUB)
    {
        if constexpr (sfpu_is_int)
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, _sub_int_, (false, 8, intmod, false), in0, in1, out, VectorMode::RC); // sub_int_tile<fmt>
        }
        else
        {
            SFPU_BINARY_CALL(sync, fp32, calculate_sfpu_binary, (false, BinaryOp::SUB, 8, fp32, DstRoundingMode::Default), in0, in1, out, VectorMode::RC);
        }
    }
    else if constexpr (TFn == BFN_MUL)
    {
        SFPU_BINARY_CALL(sync, fp32, calculate_sfpu_binary_mul, (false, BinaryOp::MUL, 8, fp32), in0, in1, out, VectorMode::RC);
    }
    else if constexpr (TFn == BFN_MAX || TFn == BFN_MIN)
    {
        constexpr bool is_max = TFn == BFN_MAX;
        if constexpr (sfpu_format == DataFormat::Int32 || sfpu_format == DataFormat::UInt32)
        {
            constexpr bool is_uint = sfpu_format == DataFormat::UInt32;
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, calculate_binary_max_min_int32, (is_max, is_uint), in0, in1, out, VectorMode::RC);
        }
        else
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, calculate_binary_max_min, (is_max), in0, in1, out, VectorMode::RC);
        }
    }
    else if constexpr (TFn == BFN_COMPARE)
    {
        constexpr SfpuType op = cmp_type<TCmp>;
        if constexpr (sfpu_is_int && (TCmp == 0 || TCmp == 1))
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, calculate_binary_eq_int, (false, 8, op, sfpu_format), in0, in1, out, VectorMode::RC);
        }
        else if constexpr (sfpu_format == DataFormat::Int32)
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, calculate_binary_comp_int32, (false, 8, op), in0, in1, out, VectorMode::RC);
        }
        else if constexpr (sfpu_is_int)
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, calculate_binary_comp_uint, (false, 8, op, sfpu_format), in0, in1, out, VectorMode::RC);
        }
        else
        {
            SFPU_BINARY_CALL(sync, DST_ACCUM_MODE, calculate_binary_comp_fp32, (false, 8, op), in0, in1, out, VectorMode::RC);
        }
    }
#endif
    (void)in0;
    (void)in1;
    (void)out;
}

} // namespace llk1_ref
