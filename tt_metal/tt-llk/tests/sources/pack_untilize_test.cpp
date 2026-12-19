// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static_assert(PACK_UNTILIZE_IS_PERF || PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "Functional pack_untilize only supports L1_TO_L1");

static constexpr std::uint32_t MAX_TILES_DEST = ckernel::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, ckernel::DstTileShape::Tile32x32>();
static_assert(BLOCK_CT_DIM <= MAX_TILES_DEST, "Block must fit in Dest register");
static_assert(BLOCK_CT_DIM + TILE_DST_CT_OFFSET <= MAX_TILES_DEST, "Block and destination offset must fit in Dest register");
static_assert(FULL_CT_DIM % BLOCK_CT_DIM == 0, "FULL_CT_DIM must be divisible by BLOCK_CT_DIM");

constexpr std::uint32_t pack_untilize_blocks_per_row()
{
    return FULL_CT_DIM / BLOCK_CT_DIM;
}

constexpr std::uint32_t pack_untilize_block_start(std::uint32_t rt, std::uint32_t block)
{
    return rt * FULL_CT_DIM + block * BLOCK_CT_DIM;
}

inline void check_pack_untilize_shape(std::uint32_t tile_count)
{
    LLK_ASSERT(tile_count == FULL_RT_DIM * FULL_CT_DIM, "TILE_CNT must match FULL_RT_DIM * FULL_CT_DIM");
}

constexpr static std::uint32_t format_size_in_bytes(std::uint32_t data_format)
{
    switch (static_cast<DataFormat>(data_format & 0xF))
    {
        case DataFormat::Int32:
        case DataFormat::Float32:
            return 4;

        case DataFormat::Float16:
        case DataFormat::Float16_b:
        case DataFormat::UInt16:
            return 2;

        default:
            return 1;
    }
}

#ifdef LLK_TRISC_UNPACK

#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_A = params.buffer_A;
#endif
    // Rows per face (TEST_FACE_R_DIM): 16 for full tiles, 1 for pool's 1x32 tiles.
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(TEST_FACE_R_DIM, num_faces);
    check_pack_untilize_shape(TILE_CNT);
    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, tensor_shape, formats.unpack_A_src, formats.unpack_A_dst);
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            // Built in place from the compile-time sizes so the shape folds; passing tensor_shape reloads it from the stack.
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces),
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces));
        PROFILER_SYNC();
    }

    {
        // Pack-only phase: L1_TO_L1 times it from unpack's start to pack's end, so every thread opens it.
        // START_PERF_MEASURE also rendezvous all threads on entry in every run type, so this empty zone
        // keeps that barrier balanced; gating it to L1_TO_L1 would hang the isolates.
        START_PERF_MEASURE("UNTILIZE_INIT")
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            if constexpr (unpack_to_dest)
            {
                // Stand in for unpack's half of the unpack-to-Dest handshake:
                // accept math's Dest index and release one tile without reading L1.
                _perf_unpack_to_dest_handshakes(LOOP_FACTOR * TILE_CNT);
            }
            else
            {
                const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(false /* tilize_en */, TILE_CNT, num_faces);
                _perf_unpack_stream_set_valid<true /* set_a */, is_fp32_dest_acc_en /* set_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t rt = 0; rt < FULL_RT_DIM; ++rt)
                {
                    for (std::uint32_t block = 0; block < pack_untilize_blocks_per_row(); ++block)
                    {
                        const std::uint32_t block_start = pack_untilize_block_start(rt, block);
                        for (std::uint32_t block_tile = 0; block_tile < BLOCK_CT_DIM; ++block_tile)
                        {
                            _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                                L1_ADDRESS(buffer_A[block_start + block_tile]), formats.unpack_A_src, formats.unpack_A_dst);
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        // Pack-only phase: L1_TO_L1 times it from unpack's start to pack's end, so every thread opens it,
        // and pack closes it only after unpack has opened it: the uninit is a few cycles long.
        ZONE_SCOPED("UNINIT")
        PROFILER_SYNC();
#if defined(LLK_PROFILER)
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            llk_profiler::sync_threads();
        }
#endif
    }
}
#endif

#ifdef LLK_TRISC_MATH

#include "llk_lib_math_wrappers.h"
#include "llk_lib_unpack_wrappers.h"
#include "params.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    constexpr bool is_int_fpu_en            = false;
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(TEST_FACE_R_DIM, num_faces);
    check_pack_untilize_shape(TILE_CNT);

    {
        START_PERF_MEASURE("INIT")
        _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, is_int_fpu_en, PackMode::Default>(
            tensor_shape, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_reconfig_remap_wrapper_(true /* remap_enable */);
        PROFILER_SYNC();
    }

    {
        // Pack-only phase: L1_TO_L1 times it from unpack's start to pack's end, so every thread opens it.
        // START_PERF_MEASURE also rendezvous all threads on entry in every run type, so this empty zone
        // keeps that barrier balanced; gating it to L1_TO_L1 would hang the isolates.
        START_PERF_MEASURE("UNTILIZE_INIT")
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (!unpack_to_dest)
            {
                const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(false /* tilize_en */, TILE_CNT, num_faces);
                // Real unpack_A posts both SrcA and SrcB dvalids; both must be consumed
                // before unpack can advance to the next face.
                _perf_math_stream_clear_valid<true /* clear_a */, true /* clear_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (std::uint32_t rt = 0; rt < FULL_RT_DIM; ++rt)
                    {
                        for (std::uint32_t block = 0; block < pack_untilize_blocks_per_row(); ++block)
                        {
                            for (std::uint32_t block_tile = 0; block_tile < BLOCK_CT_DIM; ++block_tile)
                            {
                                const std::uint32_t dst_tile = block_tile + TILE_DST_CT_OFFSET;
                                // With unpack-to-Dest this only acknowledges that Dest was consumed;
                                // BroadcastType::NONE makes the wrapper synchronize without copying data.
                                _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                    dst_tile, formats.math, formats.math);
                            }
                        }
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t rt = 0; rt < FULL_RT_DIM; ++rt)
                {
                    for (std::uint32_t block = 0; block < pack_untilize_blocks_per_row(); ++block)
                    {
                        for (std::uint32_t block_tile = 0; block_tile < BLOCK_CT_DIM; ++block_tile)
                        {
                            _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                block_tile + TILE_DST_CT_OFFSET, formats.math, formats.math);
                        }
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t rt = 0; rt < FULL_RT_DIM; ++rt)
                {
                    for (std::uint32_t block = 0; block < pack_untilize_blocks_per_row(); ++block)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                        for (std::uint32_t block_tile = 0; block_tile < BLOCK_CT_DIM; ++block_tile)
                        {
                            _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                block_tile + TILE_DST_CT_OFFSET, formats.math, formats.math);
                        }
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        // Pack-only phase: L1_TO_L1 times it from unpack's start to pack's end, so every thread opens it,
        // and pack closes it only after unpack has opened it: the uninit is a few cycles long.
        ZONE_SCOPED("UNINIT")
        PROFILER_SYNC();
#if defined(LLK_PROFILER)
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            llk_profiler::sync_threads();
        }
#endif
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "llk_pack_untilize.h"
#include "params.h"

constexpr std::uint32_t L1_ACCESS_ADDRESS_GRANULARITY = 16; // in bytes
constexpr bool UNTILIZE                               = true;
constexpr auto PACK_MODE                              = llk_test_pack_mode_v<UNTILIZE, false /* tilize */>;

inline void untilize_block(std::uint32_t output_address, std::uint32_t output_format, std::uint32_t num_faces)
{
    _llk_pack_untilize_wrapper_<
        BLOCK_CT_DIM,
        FULL_CT_DIM,
        false /* diagonal */,
        false /* narrow_row */,
        TILE_C_DIM,
        TILE_DST_CT_OFFSET,
        false /* dense */,
        is_fp32_dest_acc_en>(output_address, output_format, TEST_FACE_R_DIM, num_faces, 0 /* tile_dst_rt_offset */);
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res = params.buffer_Res;
#endif
    const std::uint32_t NUM_DATUMS_IN_TILE = TEST_FACE_R_DIM * FACE_C_DIM * num_faces;
    const std::uint32_t row_stride_16B     = (FULL_CT_DIM * NUM_DATUMS_IN_TILE * format_size_in_bytes(formats.pack_dst)) / L1_ACCESS_ADDRESS_GRANULARITY;
    const std::uint32_t block_stride_16B =
        (BLOCK_CT_DIM * ((num_faces > 2) ? num_faces / 2 : num_faces) * FACE_C_DIM * format_size_in_bytes(formats.pack_dst)) / L1_ACCESS_ADDRESS_GRANULARITY;
    check_pack_untilize_shape(TILE_CNT);

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PACK_MODE>(
            formats.pack_src, formats.pack_dst, NUM_DATUMS_IN_TILE /* tile_size */, TEST_FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PACK_MODE>();
        PROFILER_SYNC();
    }

    {
        // Production re-arms untilize separately from the hw configure (pool once per tilize round, topk per block).
        START_PERF_MEASURE("UNTILIZE_INIT")
        _llk_pack_untilize_init_wrapper_<BLOCK_CT_DIM, FULL_CT_DIM>(formats.pack_src, formats.pack_dst, TEST_FACE_R_DIM, num_faces);
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t rt = 0; rt < FULL_RT_DIM; ++rt)
                {
                    for (std::uint32_t block = 0; block < pack_untilize_blocks_per_row(); ++block)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_packer_wait_for_math_done_();
                        }
                        untilize_block(L1_ADDRESS(buffer_Res[0]) + rt * row_stride_16B + block * block_stride_16B, formats.pack_dst, num_faces);
                        // Wormhole PACK_ISOLATE also releases every section to drain the packers.
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_PACK_SECTION_RELEASE)
                        {
                            _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    {
        // The L1_TO_L1 sync makes pack close UNINIT only after unpack has opened it: on Wormhole the uninit is empty.
        ZONE_SCOPED("UNINIT")
        _llk_pack_untilize_uninit_wrapper_(formats.pack_src, TEST_FACE_R_DIM);
        PROFILER_SYNC();
#if defined(LLK_PROFILER)
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            llk_profiler::sync_threads();
        }
#endif
    }
}

#endif
