// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// Tiles a buffer holds: from the gap to the next buffer, or to the top of the stimuli region
inline std::uint32_t buffer_tiles(const Operand& buffer, const Operand& next)
{
    return (next[0] - buffer[0]) / (buffer[1] - buffer[0]);
}

inline std::uint32_t result_buffer_tiles(const Operand& buffer_Res, std::uint32_t num_tiles)
{
    const std::uint32_t to_l1_end = (PERF_COUNTERS_BASE_ADDR - buffer_Res[0]) / (buffer_Res[1] - buffer_Res[0]);
    return std::min(num_tiles, to_l1_end);
}

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"

// One block: KT_DIM K steps. A and B tile indices run on across blocks and loops and wrap to 0 where the next call
// would leave the ring_tiles_* tiles the buffers hold. A call spans (rt_dim - 1) * kt_dim + 1 tiles of A (a row apart
// by kt_dim) and ct_dim of B. A buffer that holds the whole matrix wraps exactly at each block, as a real matmul restarts.
inline void unpack_matmul_block(
    std::uint32_t& tile_a,
    std::uint32_t& tile_b,
    const Operand& buffer_A,
    const Operand& buffer_B,
    std::uint32_t ring_tiles_a,
    std::uint32_t ring_tiles_b,
    std::uint32_t tile_size_a,
    std::uint32_t tile_size_b,
    bool partial_face_a,
    bool partial_face_b,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim)
{
    const std::uint32_t span_a = (rt_dim - 1) * kt_dim + 1;
    for (std::uint32_t j = 0; j < kt_dim; j++)
    {
        if (tile_a + span_a > ring_tiles_a)
        {
            tile_a = 0;
        }
        if (tile_b + ct_dim > ring_tiles_b)
        {
            tile_b = 0;
        }
        _llk_unpack_AB_matmul_<>(
            L1_ADDRESS(buffer_A[tile_a]),
            L1_ADDRESS(buffer_B[tile_b]),
            0 /*tile_index_a*/,
            0 /*tile_index_b*/,
            tile_size_b,
            tile_size_a,
            partial_face_b,
            partial_face_a,
            ct_dim,
            rt_dim,
            kt_dim);
        tile_a += 1;
        tile_b += ct_dim;
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim = params.in0_tile_r_dim;
    const std::uint32_t in1_tile_r_dim = params.in1_tile_r_dim;

    const bool PARTIAL_FACE_A = params.PARTIAL_FACE_A;
    const bool PARTIAL_FACE_B = params.PARTIAL_FACE_B;

    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const int NUM_BLOCKS              = params.NUM_BLOCKS;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
    const Operand& buffer_A           = params.buffer_A;
    const Operand& buffer_B           = params.buffer_B;
    const Operand& buffer_Res         = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            in1_tile_r_dim < FACE_R_DIM ? in1_tile_r_dim : FACE_R_DIM,
            in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
            num_faces_B, // in1
            num_faces_A, // in0
            TILE_SIZE_UNPACK_B,
            TILE_SIZE_UNPACK_A);
        _llk_unpack_AB_matmul_init_<>(
            UNPACK_TRANSPOSE_FACES,
            CT_DIM,
            RT_DIM,
            KT_DIM,
            in1_tile_r_dim < FACE_R_DIM ? in1_tile_r_dim : FACE_R_DIM,
            in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
            num_faces_B,     // in1
            num_faces_A,     // in0
            PARTIAL_FACE_B,  // in1
            PARTIAL_FACE_A); // in0
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS);
        }
        else
        {
            const std::uint32_t RING_TILES_A = buffer_tiles(buffer_A, buffer_B);
            const std::uint32_t RING_TILES_B = buffer_tiles(buffer_B, buffer_Res);
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_A[RING_TILES_A - 1])), "unpack A buffer top address is outside L1");
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_B[RING_TILES_B - 1])), "unpack B buffer top address is outside L1");
            std::uint32_t tile_a = 0;
            std::uint32_t tile_b = 0;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    unpack_matmul_block(
                        tile_a,
                        tile_b,
                        buffer_A,
                        buffer_B,
                        RING_TILES_A,
                        RING_TILES_B,
                        TILE_SIZE_UNPACK_A,
                        TILE_SIZE_UNPACK_B,
                        PARTIAL_FACE_A,
                        PARTIAL_FACE_B,
                        CT_DIM,
                        RT_DIM,
                        KT_DIM);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_matmul.h"

// One block: the K loop, in Dest section DEST_SYNC. Without DEST_SYNC (MATH_ISOLATE) no pack thread hands Dest over.
template <bool DEST_SYNC>
inline void math_matmul_block(
    const int dst_index, const std::uint32_t ct_dim, const std::uint32_t rt_dim, const std::uint32_t kt_dim, const std::uint32_t num_tiles_in_block)
{
    if constexpr (DEST_SYNC)
    {
        _llk_math_wait_for_dest_available_<dest_sync>();
    }
    LLK_ASSERT(
        (num_tiles_in_block <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "Matmul block exceeds destination capacity");
    if constexpr (MATMUL_ROW_MOP)
    {
        // Row MOP: the block's KT_DIM K steps in one call
        _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, MATMUL_ROW_MOP>(dst_index, ct_dim, rt_dim, kt_dim);
    }
    else
    {
        for (std::uint32_t j = 0; j < kt_dim; j++)
        {
            _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL>(dst_index, ct_dim, rt_dim);
        }
    }
    if constexpr (DEST_SYNC)
    {
        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim = params.in0_tile_r_dim;
    const std::uint32_t in0_tile_c_dim = params.in0_tile_c_dim;
    const std::uint32_t in1_tile_r_dim = params.in1_tile_r_dim;
    const std::uint32_t in1_tile_c_dim = params.in1_tile_c_dim;

    const bool PARTIAL_FACE_MATH = params.PARTIAL_FACE_MATH;

    const int DST_INDEX                    = params.DST_INDEX;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const int NUM_BLOCKS              = params.NUM_BLOCKS;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, MATMUL_ROW_MOP>(
            in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, PARTIAL_FACE_MATH, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    math_matmul_block<PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE>(DST_INDEX, CT_DIM, RT_DIM, KT_DIM, NUM_TILES_IN_BLOCK);
                }
            }
        }
        PROFILER_SYNC();
    }

    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

// One block: its NUM_TILES_IN_BLOCK tiles from Dest into the result buffer, then the Dest section done. The result tile
// index runs on across blocks and loops and wraps to 0 where the next block would leave the ring_tiles_res tiles the
// buffer holds. Without WAIT_FOR_MATH (PACK_ISOLATE) no math thread hands Dest over.
template <bool WAIT_FOR_MATH>
inline void pack_matmul_block(
    std::uint32_t& tile_res, const Operand& buffer_Res, const std::uint32_t ring_tiles_res, const int dst_index, const std::uint32_t num_tiles_in_block)
{
    if constexpr (WAIT_FOR_MATH)
    {
        _llk_packer_wait_for_math_done_();
    }
    if (tile_res + num_tiles_in_block > ring_tiles_res)
    {
        tile_res = 0;
    }
    for (std::uint32_t tile = 0; tile < num_tiles_in_block; ++tile)
    {
        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(dst_index + tile, L1_ADDRESS(buffer_Res[tile_res + tile]));
    }
    tile_res += num_tiles_in_block;
    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim     = params.in0_tile_r_dim;
    const bool PARTIAL_FACE_PACK           = params.PARTIAL_FACE_PACK;
    const std::uint32_t TILE_SIZE_PACK     = params.TILE_SIZE_PACK;
    const int num_faces                    = params.num_faces;
    const int DST_INDEX                    = params.DST_INDEX;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res              = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src,
            formats.pack_dst,
            TILE_SIZE_PACK,
            in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
            TILE_C_DIM,
            num_faces,
            PARTIAL_FACE_PACK);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(
            formats.pack_dst, in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else
        {
            const std::uint32_t RING_TILES_RES = result_buffer_tiles(buffer_Res, NUM_BLOCKS * NUM_TILES_IN_BLOCK);
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_Res[RING_TILES_RES - 1])), "pack result buffer top address is outside L1");
            std::uint32_t tile_res = 0;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    pack_matmul_block<PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE>(tile_res, buffer_Res, RING_TILES_RES, DST_INDEX, NUM_TILES_IN_BLOCK);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
