// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Driver for the clamped-SiLU activation family (ckernel_sfpu_clamped_silu.h).
//
// _sfpu_sigmoid_ takes its reciprocal from sfpu_reciprocal_iter, which needs
// vConstFloatPrgm0 = 2.0f. The kernel neither programs it nor exposes an init;
// sigmoid_init<false>() is what does, on both dest_acc arms. Without it the
// reciprocal iterates against whatever the previous op left in Prgm0.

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

static constexpr ckernel::DstSync DST_SYNC = ckernel::DstSync::SyncHalf;

static constexpr int CLAMPED_SILU_ITERATIONS = 32;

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

        _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);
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
                _perf_unpack_stream_set_valid<true /* set_a */, true /* set_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                        L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "ckernel_sfpu.h"
#include "llk_lib_math_wrappers.h"
#include "llk_lib_unpack_wrappers.h"
#include "llk_math_eltwise_unary_sfpu.h"

using namespace ckernel;

template <bool sync_dest>
inline void run_math_datacopy_loop(const std::uint32_t loop_factor, const std::uint32_t tile_cnt, const FormatConfig& formats)
{
    for (std::uint32_t loop = 0; loop < loop_factor; ++loop)
    {
        for (std::uint32_t tile = 0; tile < tile_cnt; ++tile)
        {
            if constexpr (sync_dest)
            {
                _llk_math_wait_for_dest_available_<DST_SYNC>();
            }

            _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DST_SYNC, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                0 /* dst_index */, formats.math, formats.math);

            if constexpr (sync_dest)
            {
                _llk_math_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
            }
        }
    }
}

// Math only stages the tile into Dest, the activation runs on Pack.
void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
#endif
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(false /* tilize_en */, TILE_CNT, TILE_NUM_FACES);
    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<DST_SYNC, is_fp32_dest_acc_en>();

        _llk_math_eltwise_unary_datacopy_init_wrapper_<
            DataCopyType::A2D,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false /* is_int_fpu_en */,
            PackMode::Default>(ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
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
                run_math_datacopy_loop<false>(LOOP_FACTOR, TILE_CNT, formats);
            }
            else
            {
                _perf_math_stream_clear_valid<true /* clear_a */, true /* clear_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                run_math_datacopy_loop<false>(LOOP_FACTOR, TILE_CNT, formats);
            }
        }
        else
        {
            run_math_datacopy_loop<true>(LOOP_FACTOR, TILE_CNT, formats);
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_pack_common.h"
#include "llk_sfpu/ckernel_sfpu_sigmoid.h" // has to be qualified with llk_sfpu/

#define TRISC_PACK
#include "experimental/llk_sfpu/ckernel_sfpu_clamped_silu.h"
#undef TRISC_PACK

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * TILE_NUM_FACES);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_dest_init_wrapper_<DST_SYNC, is_fp32_dest_acc_en, PackMode::Default>();

        // Programs vConstFloatPrgm0 = 2.0f for the reciprocal inside _sfpu_sigmoid_.
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
        ckernel::sfpu::sigmoid_init<false /* APPROXIMATION_MODE */>();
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
#ifdef CLAMPED_SILU_RUNTIME_SCALARS
            volatile std::uint32_t scalar_bits[2]        = {CLAMPED_SILU_SCALAR0, CLAMPED_SILU_SCALAR1};
            const std::uint32_t scalar0                  = scalar_bits[0];
            [[maybe_unused]] const std::uint32_t scalar1 = scalar_bits[1];
#else
            constexpr std::uint32_t scalar0                  = CLAMPED_SILU_SCALAR0;
            [[maybe_unused]] constexpr std::uint32_t scalar1 = CLAMPED_SILU_SCALAR1;
#endif
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; ++tile)
                {
                    if constexpr (sync_with_math)
                    {
                        _llk_packer_wait_for_math_done_();
                    }

                    _llk_math_eltwise_sfpu_start_(0 /* dst_index */);

#if defined(CLAMPED_SILU_OP_GATE)
                    ckernel::sfpu::calculate_clamped_silu_gate<is_fp32_dest_acc_en, CLAMPED_SILU_ITERATIONS>(scalar0, scalar1);
#elif defined(CLAMPED_SILU_OP_UP)
                    ckernel::sfpu::calculate_clamped_up<is_fp32_dest_acc_en, CLAMPED_SILU_ITERATIONS>(scalar0);
#elif defined(CLAMPED_SILU_OP_CLAMP_ONLY)
                    ckernel::sfpu::calculate_clamped<is_fp32_dest_acc_en, CLAMPED_SILU_ITERATIONS>(scalar0);
#elif defined(CLAMPED_SILU_OP_SITU_GATE)
                    ckernel::sfpu::calculate_situ_gate<is_fp32_dest_acc_en, CLAMPED_SILU_ITERATIONS>(scalar0, scalar1);
#elif defined(CLAMPED_SILU_OP_SCALED_TANH)
                    ckernel::sfpu::calculate_scaled_tanh<is_fp32_dest_acc_en, CLAMPED_SILU_ITERATIONS>(scalar0, scalar1);
#else
#error "no CLAMPED_SILU_OP_* selected"
#endif

                    _llk_math_eltwise_sfpu_done_();

                    _llk_pack_<DST_SYNC, is_fp32_dest_acc_en, ckernel::PackMode::Default>(0 /* tile_index */, L1_ADDRESS(buffer_Res[tile]));
                    if constexpr (sync_with_math)
                    {
                        _llk_pack_dest_section_done_<DST_SYNC, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
