// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

constexpr std::uint32_t block_tiles = 4;

#ifdef LLK_TRISC_UNPACK
#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const Operand& buffer_A         = params.buffer_A;
#endif
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(false /* tilize_en */, TILE_CNT, TILE_NUM_FACES);
    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            ckernel::DEFAULT_TENSOR_SHAPE,
            ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_unpack_A_init_<BroadcastType::NONE, false /*acc_to_dest*/, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /*transpose_of_faces*/, 0 /*within_face_16x16_transpose*/, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE && unpack_to_dest)
        {
            // Stand in for direct unpack: service math's mailbox/semaphore handshake without moving data.
            for (std::uint32_t tile = 0; tile < LOOP_FACTOR * TILE_CNT; ++tile)
            {
                (void)mailbox_read(ThreadId::MathThreadId);
                wait_for_dest_available();
                t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_stream_set_valid<true /* set_a */, true /* set_b */, PERF_RUN_TYPE>(src_handshake_iters);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE, false /*acc_to_dest*/, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                        L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif

#ifdef LLK_TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "llk_lib_math_wrappers.h"
#include "llk_lib_unpack_wrappers.h"
#include "llk_math_eltwise_unary_sfpu_params.h"

#define TRISC_MATH
#include "sfpu/experimental/ckernel_sfpu_gated_reduce.h"
#undef TRISC_MATH

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR          = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT             = params.TILE_CNT;
    const std::uint32_t GATED_SCALE_BITS     = params.GATED_SCALE_BITS;
    const std::uint32_t GATED_OUT_SCALE_BITS = params.GATED_OUT_SCALE_BITS;
    const std::uint32_t GATED_LIMIT_BITS     = params.GATED_LIMIT_BITS;
    const std::uint32_t GATED_ALPHA_BITS     = params.GATED_ALPHA_BITS;
#endif
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(false /* tilize_en */, TILE_CNT, TILE_NUM_FACES);
    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false /*is_int_fpu_en*/, PackMode::Default>(
            ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
        PROFILER_SYNC();
    }

    constexpr int iterations    = GATED_REDUCE_ROWS <= 4 ? 2 : GATED_REDUCE_ROWS <= 8 ? 4 : 8;
    constexpr auto vector_mode  = GATED_REDUCE_ROWS <= 16 ? VectorMode::R : VectorMode::RC;
    constexpr auto gated_reduce = sfpu::calculate_gated_reduce<
        GATED_REDUCE_GATE,
        GATED_REDUCE_UP,
        GATED_REDUCE_GATE_SCALE,
        GATED_REDUCE_UP_SCALE,
        GATED_REDUCE_OUT_SCALE,
        is_fp32_dest_acc_en,
        iterations>;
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
                    for (std::uint32_t tile = 0; tile < TILE_CNT; ++tile)
                    {
                        _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            tile % block_tiles, formats.math, formats.math);
                    }
                }
            }
            else
            {
                _perf_math_stream_clear_valid<true /* clear_a */, true /* clear_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t base = 0; base < TILE_CNT; base += block_tiles)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                    }
                    for (std::uint32_t tile = 0; tile < block_tiles; ++tile)
                    {
                        _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            tile, formats.math, formats.math);
                    }
                    if (loop != 0 || base != 0)
                    {
                        // Approximate exp overwrites LREG12 (vConstFloatPrgm0). Reinitializing
                        // sigmoid must restore the 2.0 constant used by its reciprocal.
                        sfpu::exp_init<true /*APPROXIMATION_MODE*/, 0x3f800000 /*scale*/, true /*CLAMP_NEGATIVE*/, is_fp32_dest_acc_en>();
                    }
                    _llk_math_eltwise_unary_sfpu_init_<SfpuType::silu>();
                    sfpu::sigmoid_init<false /*APPROXIMATION_MODE*/>();
                    // Swap the scales in the last block to exercise their independent runtime arguments.
                    const auto block     = base / block_tiles;
                    const auto scale     = block == 2 ? GATED_OUT_SCALE_BITS : GATED_SCALE_BITS;
                    const auto out_scale = block == 2 ? GATED_SCALE_BITS : GATED_OUT_SCALE_BITS;
                    // First block has two experts; next has guards on both sides; last is a partial batch.
                    for (std::uint32_t gate = block; gate + 1 < block_tiles; gate += 2)
                    {
                        _llk_math_eltwise_unary_sfpu_params_(gated_reduce, gate, vector_mode, scale, out_scale, GATED_LIMIT_BITS, GATED_ALPHA_BITS);
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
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
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * TILE_NUM_FACES);
        _llk_pack_init_wrapper_<PackMode::Default, false /*zero_output*/>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, TILE_NUM_FACES);
        _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else
        {
            constexpr bool sync_with_math = PERF_RUN_TYPE == PerfRunType::L1_TO_L1;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t base = 0; base < TILE_CNT; base += block_tiles)
                {
                    if constexpr (sync_with_math)
                    {
                        _llk_packer_wait_for_math_done_();
                    }
                    for (std::uint32_t tile = 0; tile < block_tiles; ++tile)
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>(tile, L1_ADDRESS(buffer_Res[base + tile]));
                    }
                    if constexpr (sync_with_math)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
