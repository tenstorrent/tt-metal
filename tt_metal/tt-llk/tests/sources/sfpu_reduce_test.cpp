// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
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
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static constexpr std::uint32_t MAX_TILES_DEST = is_fp32_dest_acc_en ? 4 : 8;

// L1_TO_L1 is the functional path for this three-TRISC kernel. Perf runs may isolate the
// unpack, math, or pack threads, but there is no separate SFPU thread.
static_assert(PERF_RUN_TYPE != PerfRunType::SFPU_ISOLATE, "SFPU_ISOLATE requires a dedicated SFPU thread");

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#include "params.h"

template <typename Params, typename Formats>
void run_l1_to_l1_unpack([[maybe_unused]] const Params& params, const Formats& formats)
{
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                = params.buffer_A;
#endif
    const std::uint32_t num_total_tiles = NUM_TILES_IN_BLOCK * NUM_BLOCKS;
    for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
    {
        for (std::uint32_t tile = 0; tile < num_total_tiles; ++tile)
        {
            _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const std::uint32_t num_faces   = params.num_faces;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            num_faces /* num_faces_A */,
            num_faces /* num_faces_B */);
        _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            run_l1_to_l1_unpack(params, formats);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_stream_set_valid<true, false, PERF_RUN_TYPE>(TILE_CNT * LOOP_FACTOR);
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; ++tile)
                {
                    _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                        PERF_ADDRESS(PERF_INPUT_A, tile), formats.unpack_A_src, formats.unpack_A_dst);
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
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "llk_sfpu/ckernel_sfpu_reduce.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::sfpu;

// sfpu_reduce_init: the op's common SFPU init, then init_reduce.
template <DataFormat MathFormat>
inline void sfpu_reduce_init()
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::reduce>();
    ckernel::sfpu::init_reduce<POOL_TYPE, MathFormat, is_fp32_dest_acc_en>();
}

// One reduce of the Dest tile at dst_index. Direct opens the SFPU section and leaves it open, so
// sfpu_reduce_done closes it once per block. The API paths call through SFPU_UNARY_CALL like
// sfpu_reduce, which opens and drains the SFPU on every call; ApiReinit also re-runs
// sfpu_reduce_init before each call, as a kernel that interleaves another SFPU op must.
template <DataFormat MathFormat, DataFormat PackFormat>
inline void sfpu_reduce_call(const std::uint32_t dst_index, const std::uint32_t block_ct_dim, const std::uint32_t block_rt_dim)
{
    if constexpr (SFPU_REDUCE_API_DISPATCH)
    {
        if constexpr (SFPU_REDUCE_REINIT_PER_CALL)
        {
            sfpu_reduce_init<MathFormat>();
        }
        SFPU_UNARY_CALL(
            dest_sync,
            is_fp32_dest_acc_en,
            calculate_reduce,
            (POOL_TYPE, REDUCE_DIM, MathFormat, is_fp32_dest_acc_en, PackFormat),
            dst_index,
            VectorMode::RC_custom,
            block_ct_dim,
            block_rt_dim);
    }
    else
    {
        _llk_math_eltwise_sfpu_start_(dst_index);
        ckernel::sfpu::calculate_reduce<POOL_TYPE, REDUCE_DIM, MathFormat, is_fp32_dest_acc_en, PackFormat>(block_ct_dim, block_rt_dim);
    }
}

// The SFPU work on one Dest block, shared by L1_TO_L1 and MATH_ISOLATE. A column reduce runs once
// per tile on that tile's Dest index. A row reduce needs the whole block in Dest (one block) and
// reduces it in one call. MATH_ISOLATE consumes each tile's source valid that the datacopy would.
template <DataFormat MathFormat, DataFormat PackFormat, bool clear_source_valids>
inline void sfpu_reduce_block(const std::uint32_t num_tiles_in_block)
{
    for (std::uint32_t tile = 0; tile < num_tiles_in_block; ++tile)
    {
        LLK_ASSERT(
            (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "Block tile index exceeds maximum destination tiles");
        const bool reduces = (REDUCE_DIM == ReduceDim::REDUCE_COL) || (tile == 0);
        if constexpr (REDUCE_DIM == ReduceDim::REDUCE_COL)
        {
            sfpu_reduce_call<MathFormat, PackFormat>(tile, 1 /* block_ct_dim */, 1 /* block_rt_dim */);
        }
        else if (tile == 0)
        {
            sfpu_reduce_call<MathFormat, PackFormat>(0 /* dst_index */, BLOCK_CT_DIM, BLOCK_RT_DIM);
        }
        if constexpr (clear_source_valids)
        {
            if (reduces)
            {
                // A reduce just ran, which gives the unpack mock time to publish this valid.
                TTI_CLEARDVALID(1, 0);
            }
            else
            {
                // A row block's remaining tiles skip the reduce, so wait for each valid.
                _perf_math_loop_clear_valid<true, false>(1);
            }
        }
    }
    if constexpr (!SFPU_REDUCE_API_DISPATCH)
    {
        _llk_math_eltwise_sfpu_done_();
    }
}

template <DataFormat MathFormat, DataFormat PackFormat, typename Params, typename Formats>
void run_l1_to_l1_math([[maybe_unused]] const Params& params, const Formats& formats)
{
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
#endif
    // Row reduction requires all tiles in destination at once
    LLK_ASSERT(REDUCE_DIM == ReduceDim::REDUCE_COL || NUM_BLOCKS == 1, "Row reduction requires all tiles in one block");

    for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
    {
        for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
        {
            _llk_math_wait_for_dest_available_<dest_sync>();
            for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
            {
                LLK_ASSERT(
                    (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                    "Block tile index exceeds maximum destination tiles");
                _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                    tile, formats.math, formats.math);
            }
            sfpu_reduce_block<MathFormat, PackFormat, false>(NUM_TILES_IN_BLOCK);
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
#endif
    constexpr DataFormat math_format = static_cast<DataFormat>(formats.math);
    constexpr DataFormat pack_format = static_cast<DataFormat>(formats.pack_dst);
    {
        START_PERF_MEASURE("INIT")
        _llk_math_eltwise_unary_datacopy_init_wrapper_<
            DataCopyType::A2D,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            false /* is_int_fpu_en */,
            PackMode::Default>(ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        sfpu_reduce_init<math_format>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            run_l1_to_l1_math<math_format, pack_format>(params, formats);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // A 32-bit input unpacks straight into Dest, which waits on the datacopy's Dest handshake
            // rather than on source valids, so the stand-in is the L1_TO_L1 datacopy without Dest sync.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
                {
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                    {
                        _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            tile, formats.math, formats.math);
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // The L1_TO_L1 blocks without Dest sync or the datacopy.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
                {
                    sfpu_reduce_block<math_format, pack_format, true>(NUM_TILES_IN_BLOCK);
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
#include "params.h"

template <typename Params>
void run_l1_to_l1_pack([[maybe_unused]] const Params& params)
{
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
    for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
    {
        for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
        {
            _llk_packer_wait_for_math_done_();
            for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
            {
                std::uint32_t res_tile_idx = (block * NUM_TILES_IN_BLOCK) + tile;
                LLK_ASSERT(
                    (tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                    "Block tile index exceeds maximum destination tiles");
                _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(buffer_Res[res_tile_idx]));
            }
            _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, 16 * 16 * 4 /* tile_size */);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst);
        _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            run_l1_to_l1_pack(params);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += MAX_TILES_DEST)
                {
                    const std::uint32_t block_tiles = std::min(TILE_CNT - block_start, MAX_TILES_DEST);
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        LLK_ASSERT(
                            (block_tile < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(block_tile, PERF_ADDRESS(PERF_OUTPUT, block_start + block_tile));
                    }
                    // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
