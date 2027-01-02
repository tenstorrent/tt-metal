// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    // Compile-time formats can put each operand in its own buffer. Runtime formats
    // stay on the interleaved buffer_A path.
#ifndef RUNTIME_FORMATS
    constexpr bool mixed_src_formats = formats.unpack_A_src != formats.unpack_B_src;
#else
    constexpr bool mixed_src_formats = false;
#endif
    // A 32-bit mixed pair hangs: unpack-to-dest waits on a handshake the B unpack skips.
    static_assert(!(mixed_src_formats && unpack_to_dest), "mixed src formats cannot unpack to dest");
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const std::uint32_t TILE_CNT           = params.TILE_CNT;
    const Operand& buffer_A                = params.buffer_A;
    const Operand& buffer_B                = params.buffer_B;
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
#endif
    // Mocks post the same src dvalids per tile as _llk_unpack_A_.
    const std::uint32_t tile_iters = LOOP_FACTOR * TILE_CNT;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces));
        _llk_unpack_A_init_<BROADCAST_TYPE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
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
            // When unpack_to_dest is set, dest is assumed ready and math does not wait on src dvalids.
            if constexpr (!unpack_to_dest)
            {
                if constexpr (BROADCAST_TYPE == BroadcastType::NONE)
                {
                    // SrcA plus a zeroed SrcB every face, including dest_acc=No, as _llk_unpack_A_ (BroadcastType::NONE) posts them.
                    _perf_unpack_stream_set_valid<true /*set_a*/, true /*set_b*/, PERF_RUN_TYPE>(tile_iters * num_faces /*iterations*/);
                }
                else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
                {
                    _perf_unpack_stream_set_valid<false /*set_a*/, true /*set_b*/, PERF_RUN_TYPE>(tile_iters * num_faces /*iterations*/);
                }
                else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
                {
                    // Interleave per tile; bulk posting deadlocks on the 2-deep src banks.
                    _perf_unpack_stream_ab_then_b<PERF_RUN_TYPE>(1 /*paired*/, 1 /*b_only*/, tile_iters /*tiles*/);
                }
                else
                {
                    _perf_unpack_stream_set_valid<true /*set_a*/, true /*set_b*/, PERF_RUN_TYPE>(tile_iters /*iterations*/);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (mixed_src_formats)
                {
                    // Src is 2-deep, so the two operands stay in lockstep. Reconfig
                    // switches the L1 format and the tile-size GPR between them.
                    for (std::uint32_t pair = 0; pair < TILE_CNT / 2; ++pair)
                    {
                        _llk_unpack_A_<BROADCAST_TYPE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                            L1_ADDRESS(buffer_A[pair]), formats.unpack_A_src, formats.unpack_A_dst);
                        _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
                            formats.unpack_B_src, formats.unpack_B_dst, TILE_SIZE_UNPACK_B);
                        _llk_unpack_A_<BROADCAST_TYPE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                            L1_ADDRESS(buffer_B[pair]), formats.unpack_B_src, formats.unpack_B_dst);
                        _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
                            formats.unpack_A_src, formats.unpack_A_dst, TILE_SIZE_UNPACK_A);
                    }
                }
                else
                {
                    for (std::uint32_t i = 0; i < TILE_CNT; i++)
                    {
                        _llk_unpack_A_<BROADCAST_TYPE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                            L1_ADDRESS(buffer_A[i]), formats.unpack_A_src, formats.unpack_A_dst);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    _llk_unpack_A_uninit_<BROADCAST_TYPE>();
}

#endif

#ifdef LLK_TRISC_MATH

#include "ckernel_defs.h"
#include "ckernel_sfpu.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_eltwise_binary_sfpu.h"
#include "params.h"
#include "sfpu_operations.h"

using namespace ckernel::sfpu;

// SFPU_LEFT_OFFSET / SFPU_RIGHT_OFFSET: the Dest tiles an out-of-place run reads, relative to OUT_OF_PLACE_TILE,
// which it writes. Both 0: the usual run, which writes the first tile of each pair. Only the llk::sfpu op classes
// run out of place.
#ifndef SFPU_LEFT_OFFSET
#define SFPU_LEFT_OFFSET 0
#endif
#ifndef SFPU_RIGHT_OFFSET
#define SFPU_RIGHT_OFFSET 0
#endif
constexpr bool OUT_OF_PLACE               = SFPU_LEFT_OFFSET != 0 || SFPU_RIGHT_OFFSET != 0;
constexpr std::uint32_t OUT_OF_PLACE_TILE = 2;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef RUNTIME_FORMATS
    constexpr bool mixed_src_formats = formats.unpack_A_src != formats.unpack_B_src;
#else
    constexpr bool mixed_src_formats = false;
#endif
    // A 32-bit mixed pair hangs: unpack-to-dest waits on a handshake the B unpack skips.
    static_assert(!(mixed_src_formats && unpack_to_dest), "mixed src formats cannot unpack to dest");
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t TILE_CNT           = params.TILE_CNT;
    // --speed-of-light emits ZERO_POINT and OUT_ZERO_POINT as constexprs and leaves RuntimeParams empty.
    const std::uint32_t ZERO_POINT     = params.ZERO_POINT;
    const std::uint32_t OUT_ZERO_POINT = params.OUT_ZERO_POINT;
#endif
    const bool is_int_fpu_en         = false;
    constexpr DataCopyType copy_type = (BROADCAST_TYPE == BroadcastType::NONE || unpack_to_dest) ? DataCopyType::A2D : DataCopyType::B2D;
    const std::uint32_t tile_iters   = LOOP_FACTOR * TILE_CNT;
    // Mirrors production: reconfig SrcA between the two datacopies.
    [[maybe_unused]] auto copy_mixed_pair = [&](std::uint32_t tile)
    {
        _llk_math_eltwise_unary_datacopy_<copy_type, DstSync::SyncHalf, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(tile, formats.math, formats.math);
        _llk_math_reconfig_data_format_srca_<is_fp32_dest_acc_en>(formats.unpack_B_dst);
        _llk_math_eltwise_unary_datacopy_<copy_type, DstSync::SyncHalf, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(
            tile + 1, formats.math, formats.math);
        _llk_math_reconfig_data_format_srca_<is_fp32_dest_acc_en>(formats.unpack_A_dst);
    };

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_eltwise_unary_datacopy_init_wrapper_<copy_type, is_fp32_dest_acc_en, BROADCAST_TYPE, is_int_fpu_en, PackMode::Default>(
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces), formats.math);
        test_utils::call_binary_sfpu_operation_init<APPROX_MODE, is_fp32_dest_acc_en, SFPU_BINARY_OPERATION, ITERATIONS, formats.math, SFPU_SIGN_MAGNITUDE>(
            ZERO_POINT, OUT_ZERO_POINT);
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
                    for (int block = 0; block < NUM_BLOCKS; ++block)
                    {
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                        {
                            // Handshake only. Column/scalar unpack-to-dest expands the broadcast
                            // in this call, which would land in the unpack number. L1_TO_L1 below
                            // keeps BROADCAST_TYPE.
                            _llk_math_eltwise_unary_datacopy_<copy_type, DstSync::SyncHalf, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                tile, formats.math, formats.math);
#ifdef ARCH_BLACKHOLE
                            if constexpr (BROADCAST_TYPE != BroadcastType::NONE)
                            {
                                // Blackhole's _llk_unpack_A_ hands math a SrcB bank per broadcast tile; release it.
                                _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1 /*iterations*/);
                            }
#endif
                        }
                    }
                }
            }
            else if constexpr (BROADCAST_TYPE == BroadcastType::NONE)
            {
                _perf_math_stream_clear_valid<true /*clear_a*/, true /*clear_b*/, PERF_RUN_TYPE>(tile_iters * num_faces /*iterations*/);
            }
            else if constexpr (BROADCAST_TYPE == BroadcastType::ROW)
            {
                _perf_math_stream_clear_valid<false /*clear_a*/, true /*clear_b*/, PERF_RUN_TYPE>(tile_iters * num_faces /*iterations*/);
            }
            else if constexpr (BROADCAST_TYPE == BroadcastType::COL)
            {
                _perf_math_stream_ab_then_b<PERF_RUN_TYPE>(1 /*paired*/, 1 /*b_only*/, tile_iters /*tiles*/);
            }
            else
            {
                _perf_math_stream_clear_valid<true /*clear_a*/, true /*clear_b*/, PERF_RUN_TYPE>(tile_iters /*iterations*/);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    if constexpr (mixed_src_formats)
                    {
                        for (std::uint32_t pair = 0; pair < NUM_TILES_IN_BLOCK / 2; ++pair)
                        {
                            copy_mixed_pair(pair * 2);
                        }
                    }
                    else if constexpr (!unpack_to_dest)
                    {
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                        {
                            _llk_math_eltwise_unary_datacopy_<copy_type, DstSync::SyncHalf, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(
                                tile, formats.math, formats.math);
                        }
                    }

                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; tile += 2)
                    {
                        test_utils::call_binary_sfpu_operation<
                            DstSync::SyncHalf,
                            is_fp32_dest_acc_en,
                            APPROX_MODE,
                            SFPU_BINARY_OPERATION,
                            ITERATIONS,
                            formats.math,
                            SFPU_SIGN_MAGNITUDE,
                            SFPU_DST_ROUNDING_MODE>(tile, tile + 1, tile, VECTOR_MODE);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
                    if constexpr (mixed_src_formats)
                    {
                        for (std::uint32_t pair = 0; pair < NUM_TILES_IN_BLOCK / 2; ++pair)
                        {
                            copy_mixed_pair(pair * 2);
                        }
                    }
                    else
                    {
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                        {
                            _llk_math_eltwise_unary_datacopy_<copy_type, DstSync::SyncHalf, is_fp32_dest_acc_en, BROADCAST_TYPE, unpack_to_dest>(
                                tile, formats.math, formats.math);
                        }
                    }

                    if constexpr (OUT_OF_PLACE)
                    {
                        // Out of place, the op runs once, when the whole block is in Dest.
                        test_utils::call_binary_sfpu_operation<
                            DstSync::SyncHalf,
                            is_fp32_dest_acc_en,
                            APPROX_MODE,
                            SFPU_BINARY_OPERATION,
                            ITERATIONS,
                            formats.math,
                            SFPU_SIGN_MAGNITUDE,
                            SFPU_DST_ROUNDING_MODE>(
                            OUT_OF_PLACE_TILE + SFPU_LEFT_OFFSET, OUT_OF_PLACE_TILE + SFPU_RIGHT_OFFSET, OUT_OF_PLACE_TILE, VECTOR_MODE);
                    }
                    else
                    {
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; tile += 2)
                        {
                            test_utils::call_binary_sfpu_operation<
                                DstSync::SyncHalf,
                                is_fp32_dest_acc_en,
                                APPROX_MODE,
                                SFPU_BINARY_OPERATION,
                                ITERATIONS,
                                formats.math,
                                SFPU_SIGN_MAGNITUDE,
                                SFPU_DST_ROUNDING_MODE>(tile, tile + 1, tile, VECTOR_MODE);
                        }
                    }
                    _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
    _llk_math_eltwise_unary_datacopy_uninit_<BROADCAST_TYPE, unpack_to_dest>();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, 16 * 16 /* tile_size */);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst);
        _llk_pack_dest_init_wrapper_<DstSync::SyncHalf, is_fp32_dest_acc_en, PackMode::Default>();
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
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    // The SFPU writes the result on the even dest slot. Packing operand B
                    // as well would count two packs per result. tile_cnt still counts both
                    // operands, so this is one pack per normalized pair. L1_TO_L1 below
                    // still packs every dest tile for the golden.
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; tile += 2)
                    {
                        const std::uint32_t result_tile = block * NUM_TILES_IN_BLOCK + tile;
                        _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(buffer_Res[result_tile]));
#ifdef ARCH_BLACKHOLE
                        // The MoE gate writes two results per pair (score over in0, key over in1),
                        // and production packs both.
                        if constexpr (SFPU_BINARY_OPERATION == ckernel::BinaryOp::MOE_GATE_SQRT_SOFTPLUS_ADD_BIAS)
                        {
                            _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile + 1, L1_ADDRESS(buffer_Res[result_tile + 1]));
                        }
#endif
                    }
                    // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    _llk_packer_wait_for_math_done_();
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                    {
                        const std::uint32_t result_tile = block * NUM_TILES_IN_BLOCK + tile;
                        _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(buffer_Res[result_tile]));
                    }
                    _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
