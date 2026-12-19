// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Exercises llk::sfpu::eltwise (sfpu/eltwise.h). eltwise_unary / eltwise_binary / eltwise_ternary only forward to it.

#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "llk_defs.h"
#include "params.h"

// Globals
std::uint32_t unp_cfg_context              = 0;
std::uint32_t pack_sync_tile_dst_ptr       = 0;
std::uint32_t math_sync_tile_dst_index     = 0;
static constexpr ckernel::DstSync DST_SYNC = ckernel::DstSync::SyncHalf;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, TILE_NUM_FACES, TILE_NUM_FACES);

    _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        0 /* transpose_of_faces */,
        0 /* within_face_16x16_transpose */,
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, TILE_NUM_FACES),
        formats.unpack_A_src,
        formats.unpack_A_dst);

    for (std::uint32_t i = 0; i < params.NUM_BLOCKS * params.NUM_TILES_IN_BLOCK; ++i)
    {
        _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            L1_ADDRESS(params.buffer_A[i]), formats.unpack_A_src, formats.unpack_A_dst);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "ckernel_sfpu.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "sfpi.h"
#include "sfpu/eltwise.h"
#include "sfpu/span.h"

using namespace ckernel;

// The region eltwise walks. Faces outside this shape, rows past the last 4-row group the walk covers, and the odd
// columns of a one-column walk's last group must come back unmodified.
constexpr ckernel::TensorShape ELTWISE_SHAPE = ckernel::make_tensor_shape(WALK_FACE_R_DIM, WALK_FACE_C_DIM, num_faces_r_dim_A, num_faces_c_dim_A);

// One span size. A template, so the branches for the other span sizes are discarded rather than checked against
// eltwise's constraints. Every arity and copy branch is compiled, and the call picks one.
template <std::size_t SpanSize>
void eltwise_call(const int arity, const int copy)
{
    constexpr std::uint32_t OUTPUT = 2;
    constexpr std::uint32_t FIRST  = 3;
    constexpr std::uint32_t SECOND = 1;
    constexpr std::uint32_t THIRD  = 0;

    // No functor combines lanes, so the walk may run past the rows of a short face.
    constexpr auto AGNOSTIC = llk::sfpu::PaddingAgnostic::Yes;
    constexpr auto OPTIONS  = llk::sfpu::EltwiseOptions().span_size(SpanSize).create();

    if constexpr (SpanSize == 1)
    {
        if (arity == 1)
        {
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(OUTPUT, [](sfpi::vFloat a) { return -a; }, FIRST);
        }
        else if (arity == 2)
        {
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(OUTPUT, [](sfpi::vFloat a, sfpi::vFloat b) { return a - b; }, FIRST, SECOND);
        }
        else
        {
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(
                OUTPUT, [](sfpi::vFloat a, sfpi::vFloat b, sfpi::vFloat c) { return a - b - c; }, FIRST, SECOND, THIRD);
        }
    }
    else
    {
        // Every operand is a vSpan of SpanSize vectors; each arity takes a different path through vArray.
        using Span  = llk::sfpu::vSpan<SpanSize>;
        using Float = llk::sfpu::vFloatArray<SpanSize>;
        if (copy)
        {
            // Span-to-span copy through the advancing output: every lane must be loaded before the first store moves
            // Dest. A direct out = in does not compile for that reason.
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(OUTPUT, [](const Span& out, const Span& in) { out = in.load(); }, FIRST);
        }
        else if (arity == 1)
        {
            // Returns the result; integer operators flip the sign bit, then a float scalar operand. Arity 1 keeps only
            // one vArray live, so this is where scalars fit next to a span of four.
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(
                OUTPUT,
                [](const Span& a)
                {
                    llk::sfpu::vUIntArray<SpanSize> bits = llk::sfpu::map([](const sfpi::vFloat& v) { return sfpi::as<sfpi::vUInt>(v); }, Float(a));
                    bits ^= 0x80000000u;
                    return llk::sfpu::map([](const sfpi::vUInt& v) { return sfpi::as<sfpi::vFloat>(v); }, bits) * 1.0f;
                },
                FIRST);
        }
        else if (arity == 2)
        {
            // Stores the result itself.
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(
                OUTPUT, [](const Span& out, const Span& a, const Span& b) { out = Float(a) - Float(b); }, FIRST, SECOND);
        }
        else
        {
            llk::sfpu::eltwise<ELTWISE_SHAPE, AGNOSTIC, OPTIONS>(
                OUTPUT, [](const Span& a, const Span& b, const Span& c) { return Float(a) - Float(b) - Float(c); }, FIRST, SECOND, THIRD);
        }
    }
}

// Span size, arity and copy are runtime parameters: the kernel holds eltwise_call for every span size that divides the
// vectors of a face of ELTWISE_SHAPE, and runs the one asked for.
template <std::size_t... SpanSize>
void eltwise_dispatch(const std::uint32_t span_size, const int arity, const int copy)
{
    constexpr std::size_t face_vectors = llk::sfpu::vector_count(ELTWISE_SHAPE) / llk::sfpu::face_count(ELTWISE_SHAPE);
    (
        [&]
        {
            if constexpr (face_vectors % SpanSize == 0)
            {
                if (span_size == SpanSize)
                {
                    eltwise_call<SpanSize>(arity, copy);
                }
            }
        }(),
        ...);
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false /* is_int_fpu_en */, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<DST_SYNC, is_fp32_dest_acc_en>();
    _llk_math_eltwise_unary_sfpu_init_once_();

    for (int block_start = 0; block_start < params.NUM_BLOCKS; block_start++)
    {
        _llk_math_wait_for_dest_available_<DST_SYNC>();

        for (std::uint32_t block_tile = 0; block_tile < params.NUM_TILES_IN_BLOCK; ++block_tile)
        {
            // L1 -> SrcA -> DEST
            _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                block_tile, formats.math, formats.math);
        }

        eltwise_dispatch<1, 2, 4>(params.ELTWISE_SPAN_SIZE, params.ELTWISE_ARITY, params.ELTWISE_COPY);

        _llk_math_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * TILE_NUM_FACES);
    _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, TILE_NUM_FACES);
    _llk_pack_dest_init_<DST_SYNC, is_fp32_dest_acc_en>();

    for (int block_start = 0; block_start < params.NUM_BLOCKS; block_start++)
    {
        _llk_packer_wait_for_math_done_();
        for (std::uint32_t block_tile = 0; block_tile < params.NUM_TILES_IN_BLOCK; ++block_tile)
        {
            _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                block_tile, L1_ADDRESS(params.buffer_Res[block_start * params.NUM_TILES_IN_BLOCK + block_tile]));
        }
        _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
    }
}

#endif
