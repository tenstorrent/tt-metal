// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context              = 0;
std::uint32_t pack_sync_tile_dst_ptr       = 0;
std::uint32_t math_sync_tile_dst_index     = 0;
static constexpr ckernel::DstSync DST_SYNC = ckernel::DstSync::SyncHalf;

// BCAST_NORMALIZE (SFPU_BCAST_NORMALIZE): 0 runs SFPU_BINARY_OPERATION with BCAST_DIM; the others run
// the layernorm / groupnorm Welford forms (x - mean) * inv_std of sfpu_binary_bcast.h.
// The values are the Python side's _BCAST_NORMALIZE_VALUES (test_eltwise_binary_sfpu.py): change both together.
static constexpr std::uint32_t NORMALIZE_NONE          = 0;
static constexpr std::uint32_t NORMALIZE_COL           = 1; // sfpu_normalize_bcast_col
static constexpr std::uint32_t NORMALIZE_COL_TWO_TILES = 2; // sfpu_normalize_bcast_col_two_tiles
static constexpr std::uint32_t RESIDUAL_NORMALIZE_COL  = 3; // sfpu_residual_normalize_bcast_col
static constexpr std::uint32_t NORMALIZE_SCALAR        = 4; // sfpu_normalize_bcast_scalar
static constexpr bool IS_NORMALIZE                     = BCAST_NORMALIZE != NORMALIZE_NONE;

// buffer_A holds the data tile (two for the two-tile and residual forms: the second data tile or the
// residual), buffer_B the bcast tile, or the mean and inv_std statistic tiles. Dest holds them in
// that order. The plain bcast writes a third tile; the normalize forms write the data in place, as
// the compute API does.
static constexpr std::uint32_t DATA_TILES           = (BCAST_NORMALIZE == NORMALIZE_COL_TWO_TILES || BCAST_NORMALIZE == RESIDUAL_NORMALIZE_COL) ? 2 : 1;
static constexpr std::uint32_t BCAST_TILES          = IS_NORMALIZE ? 2 : 1;
static constexpr std::uint32_t INPUT_TILES_PER_LOOP = DATA_TILES + BCAST_TILES;
static constexpr std::uint32_t INPUT_TILE_A         = 0;
static constexpr std::uint32_t INPUT_TILE_A2        = INPUT_TILE_A + 1; // two-tile / residual forms only
static constexpr std::uint32_t INPUT_TILE_B         = INPUT_TILE_A + DATA_TILES;
static constexpr std::uint32_t INV_STD_TILE         = INPUT_TILE_B + 1; // normalize forms only
static constexpr std::uint32_t RESULT_TILE          = IS_NORMALIZE ? INPUT_TILE_A : INPUT_TILE_A + 2;
static constexpr std::uint32_t RESULT_TILES         = BCAST_NORMALIZE == NORMALIZE_COL_TWO_TILES ? 2 : 1;
static_assert(BCAST_NORMALIZE <= NORMALIZE_SCALAR, "Unknown BCAST_NORMALIZE");

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t num_faces   = params.num_faces;
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_B         = params.buffer_B;
#endif
    // Mocks post the same src dvalids per tile as _llk_unpack_A_.
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * INPUT_TILES_PER_LOOP * num_faces;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);

        _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */,
            0 /* within_face_16x16_transpose */,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            formats.unpack_A_src,
            formats.unpack_A_dst);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                // SrcA plus a zeroed SrcB every face, including dest_acc=No, as _llk_unpack_A_ (BroadcastType::NONE) posts them.
                _perf_unpack_stream_set_valid<true /*set_a*/, true /*set_b*/, PERF_RUN_TYPE>(src_handshake_iters /*iterations*/);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < DATA_TILES; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                        L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
                }
                for (std::uint32_t tile = 0; tile < BCAST_TILES; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                        L1_ADDRESS(buffer_B[tile]), formats.unpack_A_src, formats.unpack_A_dst);
                }
            }
        }
        PROFILER_SYNC();
    }
    _llk_unpack_A_uninit_<BroadcastType::NONE>();
}

#endif

#ifdef LLK_TRISC_MATH

#include "ckernel_sfpu.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_eltwise_binary_sfpu.h"
#include "llk_sfpu/ckernel_sfpu_binary_bcast.h"
#include "llk_sfpu/llk_math_eltwise_binary_sfpu_macros.h"

using namespace ckernel;
using namespace ckernel::sfpu;

// sfpu_normalize_bcast_scalar_init is the ROW init: no column mask or replay program.
static constexpr BroadcastType SFPU_INIT_DIM = BCAST_DIM == BroadcastType::SCALAR ? BroadcastType::ROW : BCAST_DIM;

// The compute-API call of each form: the plain bcast, or sfpu_*normalize_bcast_* through the
// binary SFPU params with VectorMode::None.
inline void run_sfpu_bcast()
{
    if constexpr (BCAST_NORMALIZE == NORMALIZE_NONE)
    {
        _llk_math_eltwise_sfpu_start_(0);
        _calculate_sfpu_binary_bcast_full_tile_<SFPU_BINARY_OPERATION, BCAST_DIM>(INPUT_TILE_A, INPUT_TILE_B, RESULT_TILE);
        _llk_math_eltwise_sfpu_done_();
    }
    else if constexpr (BCAST_NORMALIZE == NORMALIZE_COL)
    {
        SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC,
            is_fp32_dest_acc_en,
            _calculate_sfpu_normalize_bcast_col_full_tile_,
            INPUT_TILE_A,
            INPUT_TILE_B,
            RESULT_TILE,
            VectorMode::None,
            INV_STD_TILE);
    }
    else if constexpr (BCAST_NORMALIZE == NORMALIZE_COL_TWO_TILES)
    {
        SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC,
            is_fp32_dest_acc_en,
            _calculate_sfpu_normalize_bcast_col_two_tiles_,
            INPUT_TILE_A,
            INPUT_TILE_A2,
            RESULT_TILE,
            VectorMode::None,
            INPUT_TILE_B,
            INV_STD_TILE);
    }
    else if constexpr (BCAST_NORMALIZE == RESIDUAL_NORMALIZE_COL)
    {
        SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC,
            is_fp32_dest_acc_en,
            _calculate_sfpu_residual_normalize_bcast_col_full_tile_,
            INPUT_TILE_A,
            INPUT_TILE_A2,
            RESULT_TILE,
            VectorMode::None,
            INPUT_TILE_B,
            INV_STD_TILE);
    }
    else
    {
        SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
            DST_SYNC,
            is_fp32_dest_acc_en,
            _calculate_sfpu_normalize_bcast_scalar_full_tile_,
            INPUT_TILE_A,
            INPUT_TILE_B,
            RESULT_TILE,
            VectorMode::None,
            INV_STD_TILE);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t num_faces   = params.num_faces;
#endif
    const bool is_int_fpu_en                = false;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * INPUT_TILES_PER_LOOP * num_faces;
    // Datacopy every input tile into Dest (the unpacker writes them when unpack_to_dest).
    auto copy_input_tiles = [&]()
    {
        for (std::uint32_t tile = 0; tile < INPUT_TILES_PER_LOOP; ++tile)
        {
            _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                tile, formats.math, formats.math);
        }
    };

    {
        START_PERF_MEASURE("INIT")
        _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, is_int_fpu_en, PackMode::Default>(
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces), formats.math);
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<DST_SYNC, is_fp32_dest_acc_en>();
        _llk_math_eltwise_binary_sfpu_init_<SfpuType::add1>();
        _sfpu_binary_bcast_init_<SFPU_INIT_DIM>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (unpack_to_dest)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    copy_input_tiles();
                }
            }
            else
            {
                _perf_math_stream_clear_valid<true /*clear_a*/, true /*clear_b*/, PERF_RUN_TYPE>(src_handshake_iters /*iterations*/);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (!unpack_to_dest)
                {
                    copy_input_tiles();
                }

                run_sfpu_bcast();
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                _llk_math_wait_for_dest_available_<DST_SYNC>();
                copy_input_tiles();

                run_sfpu_bcast();
                _llk_math_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
    _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();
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
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t num_faces   = params.num_faces;
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * num_faces);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<DST_SYNC, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < RESULT_TILES; ++tile)
                {
                    _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(RESULT_TILE + tile, L1_ADDRESS(buffer_Res[tile]));
                }
                // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                if constexpr (PERF_PACK_SECTION_RELEASE)
                {
                    _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                _llk_packer_wait_for_math_done_();
                for (std::uint32_t tile = 0; tile < RESULT_TILES; ++tile)
                {
                    _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(RESULT_TILE + tile, L1_ADDRESS(buffer_Res[tile]));
                }
                _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
}

#endif
