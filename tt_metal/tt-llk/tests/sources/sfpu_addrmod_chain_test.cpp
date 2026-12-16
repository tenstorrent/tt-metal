// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Dest row-advance invariant (dest += 2 per op) across chained SFPU ops. Float32 Dest, tiles 0-1 are operated on,
// tiles 2-3 are untouched guards. CHAIN_MODE:
//   1: hardshrink_init, hardshrink(t0), less_than_zero(t1) without init     (op after hardshrink needs dest += 2)
//   2: threshold_init,  threshold(t0),  less_than_zero(t1) without init     (op after threshold needs dest += 2)
//   3: hardshrink_init, square(t1), hardshrink(t0)                          (square between init and call)
//   4: threshold_init,  square(t1), threshold(t0)

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static constexpr ckernel::DstSync DST_SYNC = ckernel::DstSync::SyncHalf;
static constexpr std::uint32_t TILE_COUNT  = 4;
static constexpr std::uint32_t ROWS_PER_FACE = 8; // Dest rows per face call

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

    _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);

    for (std::uint32_t tile = 0; tile < TILE_COUNT; ++tile)
    {
        _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            L1_ADDRESS(params.buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "ckernel_sfpu.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
// clang-format off
// The macros header must come before ckernel_sfpu_comp.h.
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
// clang-format on
#include "llk_sfpu/ckernel_sfpu_comp.h"
#include "llk_sfpu/ckernel_sfpu_hardshrink.h"
#include "llk_sfpu/ckernel_sfpu_square.h"
#include "llk_sfpu/ckernel_sfpu_threshold.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<DST_SYNC, is_fp32_dest_acc_en>();

    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false /* is_int_fpu_en */, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
    // The checks assume linear Dest rows; an earlier pack_untilize test on the same core leaves remapping on
    // (Blackhole; a no-op on Wormhole).
    _llk_math_reconfig_remap_wrapper_(false /*remap_enable*/);

    _llk_math_wait_for_dest_available_<DST_SYNC>();

    for (std::uint32_t tile = 0; tile < TILE_COUNT; ++tile)
    {
        _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
            tile, formats.math, formats.math);
    }
    _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();

#if CHAIN_MODE == 1 || CHAIN_MODE == 3
    llk_math_eltwise_unary_sfpu_init<SfpuType::hardshrink, is_fp32_dest_acc_en>();
#else
    llk_math_eltwise_unary_sfpu_init<SfpuType::threshold, is_fp32_dest_acc_en>();
#endif

#if CHAIN_MODE == 3 || CHAIN_MODE == 4
    SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_square, (APPROX_MODE, is_fp32_dest_acc_en, ROWS_PER_FACE), 1, VectorMode::RC);
#endif

#if CHAIN_MODE == 1 || CHAIN_MODE == 3
    SFPU_UNARY_CALL(
        DST_SYNC,
        is_fp32_dest_acc_en,
        calculate_hardshrink,
        (APPROX_MODE, ROWS_PER_FACE, is_fp32_dest_acc_en),
        0,
        VectorMode::RC,
        0x3f000000u /* param0: lambda = 0.5f */);
#else
    SFPU_UNARY_CALL(
        DST_SYNC, is_fp32_dest_acc_en, _calculate_threshold_, (APPROX_MODE, ROWS_PER_FACE, float), 0, VectorMode::RC, 5.0f /* threshold */, 10.0f /* value */);
#endif

#if CHAIN_MODE == 1 || CHAIN_MODE == 2
    SFPU_UNARY_CALL(DST_SYNC, is_fp32_dest_acc_en, calculate_comp, (APPROX_MODE, SfpuType::less_than_zero, ROWS_PER_FACE), 1, VectorMode::RC);
#endif

    _llk_math_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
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
    _llk_pack_dest_init_wrapper_<DST_SYNC, is_fp32_dest_acc_en, PackMode::Default>();

    _llk_packer_wait_for_math_done_();
    for (std::uint32_t tile = 0; tile < TILE_COUNT; ++tile)
    {
        _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(params.buffer_Res[tile]));
    }
    _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
}

#endif
