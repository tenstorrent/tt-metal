// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 SFPU building blocks (the tt-metal compute API calls, expanded on the thread they run on) for
// the LLK1-only variants of the LLK 2.0 vec / Dest-op tests. Companion of llk1_ref.h (include that first).
//
// Each function mirrors one tt-metal compute API call with APPROX = false and DST_ACCUM_MODE = is_fp32_dest_acc_en:
//   exp_init / exp<VectorMode>         exp_tile_init<false> + exp_tile<false>(idst, vector_mode)          (math)
//   exp_init<pack> / exp<.., pack>     exp_packthread_tile_init<false> + exp_packthread_tile<false>(...)  (pack)
//   binary_init<op> / add,mul_binary   add/mul_binary_tile_init + add/mul_binary_tile(i0, i1, o, RC)      (math)
//   add_int_init / add_int<fmt>        add_int_tile_init + add_int_tile<fmt>(i0, i1, o)                   (math)
//   where_init / where<fmt>            where_tile_init + where_tile<fmt>(i0, i1, i2, o)                    (math)
//   transpose_dest_init / transpose_dest<is_32bit>   transpose_dest_init + transpose_dest (unpack: SrcB dummy valid)
// sources: tt_metal/hw/inc/api/compute/{eltwise_unary/exp.h, eltwise_binary_sfpu.h, add_int_sfpu.h,
// eltwise_unary/where.h, transpose_dest.h}. The harness's own SFPU tests use the same calls
// (tests/sources/{eltwise_unary_sfpu,sfpu_binary,sfpu_ternary,transpose_dest}_test.cpp).

#pragma once

#include <cstdint>

#include "llk1_ref.h"

#if defined(LLK_TRISC_MATH) || defined(LLK_TRISC_PACK)
#include "ckernel_sfpu.h"
#include "llk_sfpu/ckernel_sfpu_exp.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#endif
#ifdef LLK_TRISC_MATH
#include "llk_math_transpose_dest.h"
#include "llk_sfpu/ckernel_sfpu_add_int.h"
#include "llk_sfpu/ckernel_sfpu_binary.h"
#include "llk_sfpu/ckernel_sfpu_where.h"
#include "llk_sfpu/llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_sfpu/llk_math_eltwise_ternary_sfpu_macros.h"
#endif

namespace llk1_ref
{

enum class SfpuThread : std::uint32_t
{
    Math = 0,
    Pack = 1,
};

/// The logical format the SFPU entry points take (the math format reports Float32 as Tf32).
inline constexpr DataFormat sfpu_format =
    static_cast<DataFormat>(formats.math) == DataFormat::Tf32 ? DataFormat::Float32 : static_cast<DataFormat>(formats.math);

/// sfpi's dst_reg[] expects the Dest RWC back at the tile-0 base after A2D copies (sfpu_ternary_test.cpp).
inline void copy_done()
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// exp (Exact: approx = false, scale 1.0, ClampToNegative), on the math or the pack thread.
// ---------------------------------------------------------------------------------------------------------------

template <SfpuThread T = SfpuThread::Math>
inline void exp_init()
{
#if defined(LLK_TRISC_MATH) || defined(LLK_TRISC_PACK)
    constexpr bool here = (T == SfpuThread::Math) == on_math;
    if constexpr (here)
    {
        llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>(ckernel::sfpu::exp_init<false, 0x3F800000, true, is_fp32_dest_acc_en>);
    }
#endif
}

template <SfpuThread T = SfpuThread::Math>
inline void exp(std::uint32_t dst_index, VectorMode vector_mode)
{
#if defined(LLK_TRISC_MATH) || defined(LLK_TRISC_PACK)
    constexpr bool here = (T == SfpuThread::Math) == on_math;
    if constexpr (here)
    {
        SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_exponential, (false, is_fp32_dest_acc_en, false, 8, true), dst_index, vector_mode, p_sfpu::kCONST_1_FP16B);
    }
#endif
    (void)dst_index;
    (void)vector_mode;
}

/// Pack thread, after its SFPU work and before pack_tile (as sdpa's exp_packthread users do).
inline void pack_wait_sfpu()
{
#ifdef LLK_TRISC_PACK
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// Two-operand (float): add_binary_tile / mul_binary_tile, VectorMode::RC.
// ---------------------------------------------------------------------------------------------------------------

template <BinaryOp OP>
inline void binary_init()
{
#ifdef LLK_TRISC_MATH
    SFPU_BINARY_INIT_FN(unused, ckernel::sfpu::sfpu_binary_init, (false, OP));
#endif
}

template <BinaryOp OP>
inline void binary(std::uint32_t in0, std::uint32_t in1, std::uint32_t out)
{
#ifdef LLK_TRISC_MATH
    static_assert(OP == BinaryOp::ADD || OP == BinaryOp::MUL);
    if constexpr (OP == BinaryOp::MUL)
    {
        SFPU_BINARY_CALL(sync, is_fp32_dest_acc_en, calculate_sfpu_binary_mul, (false, BinaryOp::MUL, 8, is_fp32_dest_acc_en), in0, in1, out, VectorMode::RC);
    }
    else
    {
        SFPU_BINARY_CALL(
            sync,
            is_fp32_dest_acc_en,
            calculate_sfpu_binary,
            (false, BinaryOp::ADD, 8, is_fp32_dest_acc_en, DstRoundingMode::Default),
            in0,
            in1,
            out,
            VectorMode::RC);
    }
#endif
    (void)in0;
    (void)in1;
    (void)out;
}

// ---------------------------------------------------------------------------------------------------------------
// add_int_tile<fmt> (Int32 / UInt32 / UInt16; two's complement, SIGN_MAGNITUDE_FORMAT = false).
// ---------------------------------------------------------------------------------------------------------------

inline void add_int_init()
{
#ifdef LLK_TRISC_MATH
    SFPU_BINARY_INIT(unused);
#endif
}

template <DataFormat fmt>
inline void add_int(std::uint32_t in0, std::uint32_t in1, std::uint32_t out)
{
#ifdef LLK_TRISC_MATH
    static_assert(fmt == DataFormat::Int32 || fmt == DataFormat::UInt32 || fmt == DataFormat::UInt16);
    constexpr InstrModLoadStore mode = fmt == DataFormat::UInt16 ? InstrModLoadStore::UINT16 : InstrModLoadStore::INT32;
    SFPU_BINARY_CALL(sync, is_fp32_dest_acc_en, _add_int_, (false, 8, mode, false), in0, in1, out, VectorMode::RC);
#endif
    (void)in0;
    (void)in1;
    (void)out;
}

// ---------------------------------------------------------------------------------------------------------------
// where_tile<fmt>: Blackhole issues the whole tile as one 32-row call (VectorMode::None).
// ---------------------------------------------------------------------------------------------------------------

inline void where_init()
{
#ifdef LLK_TRISC_MATH
    SFPU_TERNARY_INIT_FN(where, ckernel::sfpu::_init_where_, (false));
#endif
}

template <DataFormat fmt>
inline void where(std::uint32_t cond, std::uint32_t on_true, std::uint32_t on_false, std::uint32_t out)
{
#ifdef LLK_TRISC_MATH
    SFPU_TERNARY_CALL(sync, is_fp32_dest_acc_en, _calculate_where_, (false, fmt, 32), cond, on_true, on_false, out, VectorMode::None);
#endif
    (void)cond;
    (void)on_true;
    (void)on_false;
    (void)out;
}

// ---------------------------------------------------------------------------------------------------------------
// transpose_dest<is_32bit, transpose_of_faces = true>: in-place 32x32 transpose of a Dest tile. The unpacker marks
// SrcB valid once per tile (llk_unpack_set_srcb_dummy_valid) so the math MOVB2D/MOVD2B sequence can run.
// ---------------------------------------------------------------------------------------------------------------

template <bool is_32bit>
inline void transpose_dest_init()
{
#ifdef LLK_TRISC_MATH
    _llk_math_transpose_dest_init_<true, is_32bit>();
#endif
}

template <bool is_32bit>
inline void transpose_dest(std::uint32_t dst_index)
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_set_srcb_dummy_valid_();
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_transpose_dest_wrapper_<is_fp32_dest_acc_en, true, is_32bit>(dst_index);
#endif
    (void)dst_index;
}

} // namespace llk1_ref
