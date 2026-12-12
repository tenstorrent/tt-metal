// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TEST ONLY. LLK 1.0 SFPU calls of the "special" functions (OP-SFPU-TYPECAST, -RAND, -REDUCE, -TRIANGLE-SOLVE) for
// the LLK1-only variants of the LLK 2.0 tests. Companion of llk1_ref.h (include that first; llk1_ref_sfpu.h is not
// needed). Each function is the tt-metal compute API call expanded on the thread it runs on, with APPROX = false and
// DST_ACCUM_MODE = is_fp32_dest_acc_en, DST_SYNC_MODE = SyncHalf:
//   typecast_init<IN, OUT> / typecast<IN, OUT>  typecast_tile_init<IN, OUT>() + typecast_tile<IN, OUT>(idst)
//                                               (api/compute/eltwise_unary/typecast.h, the Blackhole branch verbatim)
//   rand_init(seed) / rand(idst, from, scale)   rand_tile_init(seed) + rand_tile(idst, from, scale)   (eltwise_unary/rand.h)
//   floor_init / floor(idst)                    rounding_op_tile_init() + floor_tile(idst)            (eltwise_unary/rounding.h)
//   reduce_init<pool, fmt> / reduce<pool, fmt, dim>(idst)
//                                               sfpu_reduce_init<pool, fmt>() + sfpu_reduce<pool, fmt, dim>(idst, 1, 1)
//                                               (compute_kernel_api.h; one tile, ct_dim = rt_dim = 1 as reduce.cpp)
//   triangle_solve_init / triangle_solve<L_FMT, L_NEGATED>(l1_addr, idst_in, idst_out)
//                                               triangle_solve_tile_init() + triangle_solve_tile<L_FMT, L_NEGATED>(cb_l, 0,
//                                               idst_in, idst_out) with the L tile's L1 address given directly (the
//                                               compute API resolves it on unpack and mailboxes it; unpack then waits for
//                                               MATH's release, llk_unpack_triangle_solve_wait_l_released)

#pragma once

#include <cstdint>

#include "llk1_ref.h"

#ifdef LLK_TRISC_MATH
#include "ckernel_sfpu.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_sfpu/ckernel_sfpu_rand.h"
#include "llk_sfpu/ckernel_sfpu_reduce.h"
#include "llk_sfpu/ckernel_sfpu_rounding_ops.h"
#include "llk_sfpu/ckernel_sfpu_typecast.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#if LLK1_REF_TRIANGLE_SOLVE
// llk_math_triangle_solve_sfpu_entry.h itself pulls tt-metal firmware headers (internal/tt-1xx/risc_common.h ->
// noc_overlay_parameters.h, sanitizer/api.h) the LLK test build does not have; llk1_ref::triangle_solve expands
// it verbatim below from the headers it really uses.
#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "llk_sfpu/llk_triangle_solve_sync.h"
#include "sfpu/ckernel_sfpu_triangle_solve.h"
#endif
#endif
#if defined(LLK_TRISC_UNPACK) && LLK1_REF_TRIANGLE_SOLVE
#include "llk_sfpu/llk_triangle_solve_sync.h"
#endif

namespace llk1_ref
{

/// tt-metal copy_init(cb) as the typecast kernel runs it: like llk1_ref::copy_init, but with the compute API's
/// default is_int_fpu_en = false for every format (llk_math_unary_datacopy_api.h); llk1_ref::copy_init enables the
/// integer FPU path for integer formats, which the UInt16 <-> Float16_b typecast in a 16-bit Dest refuses.
inline void copy_init_metal()
{
#ifdef LLK_TRISC_UNPACK
    _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        0, 0, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.unpack_A_src, formats.unpack_A_dst);
#endif
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false>(
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, 4), formats.math);
#endif
}

// ---------------------------------------------------------------------------------------------------------------
// typecast_tile<IN, OUT>: Blackhole branch of api/compute/eltwise_unary/typecast.h (generated from it verbatim:
// MATH() removed, APPROX -> false, DST_SYNC_MODE -> SyncHalf).
// ---------------------------------------------------------------------------------------------------------------

template <std::uint32_t IN_DTYPE, std::uint32_t OUT_DTYPE>
inline void typecast_init()
{
#ifdef LLK_TRISC_MATH
    constexpr DataFormat in_format  = static_cast<DataFormat>(IN_DTYPE);
    constexpr DataFormat out_format = static_cast<DataFormat>(OUT_DTYPE);
    if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Float16_b)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_fp32_to_fp16b<false>);
    }
    else if constexpr (in_format == DataFormat::UInt16 && (out_format == DataFormat::UInt32 || out_format == DataFormat::Int32))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint16_to_uint32<false>);
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::UInt16)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint32_to_uint16<false>);
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::UInt16)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_int32_to_uint16<false>);
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Float32)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint32_to_fp32<false>);
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Float32)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_int32_to_fp32<false>);
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Float32)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint16_to_fp32<false>);
    }
    else if constexpr (
        in_format == DataFormat::UInt16 && (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint16_to_fp16b<false>);
    }
    else if constexpr (
        in_format == DataFormat::Int32 && (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_int32_to_fp16b<false>);
    }
    else if constexpr (
        in_format == DataFormat::UInt32 && (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint32_to_fp16b<false>);
    }
    else if constexpr (
        (in_format == DataFormat::Float32 || in_format == DataFormat::Float16_b || in_format == DataFormat::Bfp8_b || in_format == DataFormat::Bfp4_b) &&
        out_format == DataFormat::UInt16)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_fp32_to_uint16<false>);
    }
    else if constexpr (
        (in_format == DataFormat::Float32 || in_format == DataFormat::Float16_b || in_format == DataFormat::Bfp8_b || in_format == DataFormat::Bfp4_b) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_fp32_to_uint8<false>);
    }
    else if constexpr (
        (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint_to_uint8<false>);
    }
    else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::Float32)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint32_to_fp32<false>);
    }
    else if constexpr (
        in_format == DataFormat::UInt8 && (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint32_to_fp16b<false>);
    }
    else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::UInt16)
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_uint32_to_uint16<false>);
    }
    else if constexpr (
        in_format == DataFormat::Int8 && (out_format == DataFormat::Int32 || out_format == DataFormat::UInt32 || out_format == DataFormat::UInt16))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_int8_input<false>);
    }
    else if constexpr (
        in_format == DataFormat::Int8 &&
        (out_format == DataFormat::Float32 || out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast>(sfpu::init_typecast_int8_to_fp32<false>);
    }
    else
    {
        ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::typecast, is_fp32_dest_acc_en>();
    }
#endif
}

template <std::uint32_t IN_DTYPE, std::uint32_t OUT_DTYPE>
inline void typecast(std::uint32_t dst_index)
{
#ifdef LLK_TRISC_MATH
    constexpr DataFormat in_format  = static_cast<DataFormat>(IN_DTYPE);
    constexpr DataFormat out_format = static_cast<DataFormat>(OUT_DTYPE);
    static_assert(is_fp32_dest_acc_en || (in_format != DataFormat::Int8 && out_format != DataFormat::Int8), "Int8 typecast requires Dest in 32 bit mode");

    if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint16, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Float16_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint16_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Float16_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_int32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Int32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_int32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Float32)
    {
        // no SFPU kernel needed, handled by packer
    }
    else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Float16_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint16, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Float32)
    {
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_uint16_to_fp32, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Int32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_int32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Float32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_int32_to_fp32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint16, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Bfp8_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint16_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Int32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_int32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Bfp8_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_int32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::UInt32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Float16_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::UInt32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Float32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_fp32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::UInt32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Bfp8_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::UInt32)
    {
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_uint16_to_uint32, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Int32)
    {
        // Calls same kernel as UInt32 case
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_uint16_to_uint32, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_uint16, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_int32_to_uint16, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Float16_b)
    {
        // no SFPU kernel needed, handled by unpacker
    }
    else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Bfp8_b)
    {
        // no SFPU kernel needed, handled by packer
    }
    else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Float32)
    {
        // no SFPU kernel needed, handled by unpacker/packer
    }
    else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Bfp8_b)
    {
        // no SFPU kernel needed, handled by packer
    }
    else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(
            sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint16, (false, 8 /* ITERATIONS */, is_fp32_dest_acc_en), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt16 && out_format == DataFormat::Bfp4_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint16_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Int32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_int32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Int32 && out_format == DataFormat::Bfp4_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_int32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::UInt32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt32 && out_format == DataFormat::Bfp4_b)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Float16_b)
    {
        // no SFPU kernel needed, handled by unpacker
    }
    else if constexpr (in_format == DataFormat::Float16_b && out_format == DataFormat::Bfp4_b)
    {
        // no SFPU kernel needed, handled by packer
    }
    else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Bfp8_b)
    {
        // no SFPU kernel needed, handled by unpacker
    }
    else if constexpr (in_format == DataFormat::Bfp8_b && out_format == DataFormat::Bfp4_b)
    {
        // no SFPU kernel needed, handled by packer
    }
    else if constexpr (in_format == DataFormat::Bfp4_b && out_format == DataFormat::Float32)
    {
        // no SFPU kernel needed, handled by unpacker/packer
    }
    else if constexpr (in_format == DataFormat::Float32 && out_format == DataFormat::Bfp4_b)
    {
        // no SFPU kernel needed, handled by packer
    }
    else if constexpr (
        (in_format == DataFormat::Float32 || in_format == DataFormat::Float16_b || in_format == DataFormat::Bfp8_b || in_format == DataFormat::Bfp4_b) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8))
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_fp32_to_uint8, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (
        (in_format == DataFormat::Int32 || in_format == DataFormat::UInt32 || in_format == DataFormat::UInt16) &&
        (out_format == DataFormat::UInt8 || out_format == DataFormat::Int8))
    {
        (SFPU_UNARY_CALL(
            sync,
            is_fp32_dest_acc_en,
            calculate_typecast_uint_to_uint8,
            (false, 8 /* ITERATIONS */, (in_format == DataFormat::UInt16)),
            dst_index,
            VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::Float32)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_fp32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (
        in_format == DataFormat::UInt8 && (out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_fp16b, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr (in_format == DataFormat::UInt8 && (out_format == DataFormat::Int32 || out_format == DataFormat::UInt32))
    {
        // No SFPU kernel needed.
    }
    else if constexpr (in_format == DataFormat::UInt8 && out_format == DataFormat::UInt16)
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_uint32_to_uint16, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
    else if constexpr ((in_format == DataFormat::UInt8 && out_format == DataFormat::Int8) || (in_format == DataFormat::Int8 && out_format == DataFormat::UInt8))
    {
        // No SFPU kernel needed.
    }
    else if constexpr (
        in_format == DataFormat::Int8 && (out_format == DataFormat::Int32 || out_format == DataFormat::UInt32 || out_format == DataFormat::UInt16))
    {
        (SFPU_UNARY_CALL(
            sync,
            is_fp32_dest_acc_en,
            calculate_typecast_int8_to_int32,
            (false, 8 /* ITERATIONS */, (out_format == DataFormat::UInt16) /* CLAMP_TO_UINT16 */),
            dst_index,
            VectorMode::RC));
    }
    else if constexpr (
        in_format == DataFormat::Int8 &&
        (out_format == DataFormat::Float32 || out_format == DataFormat::Float16_b || out_format == DataFormat::Bfp8_b || out_format == DataFormat::Bfp4_b))
    {
        (SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, calculate_typecast_int8_to_fp32, (false, 8 /* ITERATIONS */), dst_index, VectorMode::RC));
    }
#endif
    (void)dst_index;
}

// ---------------------------------------------------------------------------------------------------------------
// rand_tile_init(seed) / rand_tile(idst, from, scale); rounding_op_tile_init() / floor_tile(idst).
// ---------------------------------------------------------------------------------------------------------------

inline void rand_init(std::uint32_t seed)
{
#ifdef LLK_TRISC_MATH
    constexpr std::uint32_t stream_id              = 0;
    constexpr std::uint32_t stream_seed_multiplier = 0x9E3779B9U;
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>(sfpu::rand_init<false>, seed + stream_id * stream_seed_multiplier);
#endif
    (void)seed;
}

inline void rand(std::uint32_t dst_index, std::uint32_t from, std::uint32_t scale)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, rand, (false), dst_index, VectorMode::RC, from, scale);
#endif
    (void)dst_index;
    (void)from;
    (void)scale;
}

inline void floor_init()
{
#ifdef LLK_TRISC_MATH
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused, is_fp32_dest_acc_en>();
#endif
}

inline void floor(std::uint32_t dst_index)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(sync, is_fp32_dest_acc_en, _calculate_floor_, (false, 8), dst_index, VectorMode::RC);
#endif
    (void)dst_index;
}

// ---------------------------------------------------------------------------------------------------------------
// sfpu_reduce_init<pool, fmt>() / sfpu_reduce<pool, fmt, dim>(idst, 1, 1).
// ---------------------------------------------------------------------------------------------------------------

template <PoolType pool_type, DataFormat format>
inline void reduce_init()
{
#ifdef LLK_TRISC_MATH
    ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::reduce>(sfpu::init_reduce<pool_type, format, is_fp32_dest_acc_en>, 1 /* block_ct_dim */);
#endif
}

template <PoolType pool_type, DataFormat format, ReduceDim reduce_dim>
inline void reduce(std::uint32_t dst_index)
{
#ifdef LLK_TRISC_MATH
    SFPU_UNARY_CALL(
        sync, is_fp32_dest_acc_en, calculate_reduce, (pool_type, reduce_dim, format, is_fp32_dest_acc_en), dst_index, VectorMode::RC_custom, 1u, 1u);
#endif
    (void)dst_index;
}

// ---------------------------------------------------------------------------------------------------------------
// triangle_solve_tile_init() / triangle_solve_tile<L_FORMAT, L_NEGATED, L_CACHED = true>(cb_l, 0, idst_in, idst_out).
// ---------------------------------------------------------------------------------------------------------------

#if LLK1_REF_TRIANGLE_SOLVE
namespace detail
{
/// set_l1_data_cache<enable>() of tt_metal/hw/inc/internal/tt-1xx/risc_common.h:149-178 verbatim (Blackhole,
/// ENABLE_HW_CACHE_INVALIDATION undefined as in tt-metal's default build).
template <bool enable>
inline __attribute__((always_inline)) void set_l1_data_cache()
{
    if constexpr (enable)
    {
        asm(R"ASM(
            li t1, 0x8
            csrrc zero, 0x7c0, t1
             )ASM" ::
                : "t1");
        asm(R"ASM(
            li   t1, 0x1
            slli t1, t1, 24
            fence
            csrrs zero, 0x7c0, t1
            )ASM" ::
                : "t1");
    }
    else
    {
        asm(R"ASM(
            fence
            li t1, 0x8
            csrrs zero, 0x7c0, t1
             )ASM" ::
                : "t1");
    }
}
} // namespace detail

/// triangle_solve_tile_init(): llk_math_triangle_solve_sfpu_init() = llk_math_eltwise_binary_sfpu_init<
/// SfpuType::triangle_solve>() (SAN_HOOK dropped).
inline void triangle_solve_init()
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_binary_sfpu_init_<SfpuType::triangle_solve>();
#endif
}

/// triangle_solve_tile<L_FORMAT, L_NEGATED>(cb_l, 0, idst_in, idst_out) with the L tile's L1 byte address given:
/// MATH runs llk_math_triangle_solve_sfpu_tile<L_FORMAT, L_NEGATED, /*L_CACHED=*/true>
/// (llk_math_triangle_solve_sfpu_entry.h, verbatim; ENABLE_L1_DATA_CACHE undefined so the cache is switched on for
/// the solve and back off), UNPACK runs llk_unpack_triangle_solve_wait_l_released().
template <DataFormat L_FORMAT, bool L_NEGATED>
inline void triangle_solve(std::uint32_t l1_base, std::uint32_t idst_in, std::uint32_t idst_out)
{
#ifdef LLK_TRISC_MATH
    _llk_math_eltwise_sfpu_assert_dst_index_<sync>(idst_in, "triangle_solve_tile: idst_in out of range");
    _llk_math_eltwise_sfpu_assert_dst_index_<sync>(idst_out, "triangle_solve_tile: idst_out out of range");
    LLK_ASSERT(idst_in != idst_out, "triangle_solve_tile: idst_out must differ from idst_in");
    detail::set_l1_data_cache<true>();
    asm("fence"); // invalidate_l1_cache()
    _llk_math_eltwise_sfpu_start_(0 /*dst_index*/);
    ckernel::sfpu::_triangle_solve_tile_<L_FORMAT, L_NEGATED>(idst_in, idst_out, l1_base);
    detail::set_l1_data_cache<false>();
    asm("fence");
    ckernel::llk_math_triangle_solve_release_l();
    _llk_math_eltwise_sfpu_done_();
#endif
#ifdef LLK_TRISC_UNPACK
    ckernel::llk_unpack_triangle_solve_wait_l_released();
#endif
    (void)l1_base;
    (void)idst_in;
    (void)idst_out;
}
#endif

} // namespace llk1_ref
