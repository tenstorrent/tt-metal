// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>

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

// UNPACK_TILIZE_MAIN (driver flag): the unpack is _llk_unpack_tilize_main_ and the math thread takes its MATH_DONE post back itself (Blackhole only)
#ifndef UNPACK_TILIZE_MAIN
#define UNPACK_TILIZE_MAIN 0
#endif

// UNPACK_TILIZE_NARROW (driver flag): the tiles are narrow (32x16), two 16x16 faces stacked vertically
#ifndef UNPACK_TILIZE_NARROW
#define UNPACK_TILIZE_NARROW 0
#endif
static constexpr bool TEST_NARROW_TILE = UNPACK_TILIZE_NARROW != 0;

static_assert(PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE, "Math isolation not supported for unpack_tilize");

#ifdef LLK_TRISC_UNPACK

#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
    const std::uint32_t BLOCK_RT_DIM = params.BLOCK_RT_DIM;
    const Operand& buffer_A          = params.buffer_A;
#endif
    // TEST_FACE_DIMS is a template parameter, so the inits fold face_r_dim at compile time.
    constexpr std::uint32_t face_r_dim = TEST_FACE_R_DIM;
    LLK_ASSERT(BLOCK_RT_DIM * BLOCK_CT_DIM == TILE_CNT, "BLOCK_RT_DIM * BLOCK_CT_DIM must be equal to TILE_CNT");

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, face_r_dim, face_r_dim, num_faces, num_faces);
        _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, BLOCK_CT_DIM, face_r_dim, TEST_NARROW_TILE, num_faces);
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            // Zero aliases bottom faces to top faces on Wormhole, so perf must use the functional block stride too.
            [[maybe_unused]] const std::uint32_t block_ct_dim = _llk_unpack_tilize_block_ct_dim_wrapper_(BLOCK_CT_DIM);

            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                std::uint32_t read_offset = 0;
                for (std::uint32_t i = 0; i < BLOCK_RT_DIM; ++i)
                {
                    // REINIT_PER_BLOCK brackets every block row with the unpack init and uninit: the unpack
                    // side of kernels that call tilize_init / tilize_block / tilize_uninit per block. The
                    // math datacopy and pack re-init of those calls are not timed here.
                    if constexpr (REINIT_PER_BLOCK)
                    {
                        _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, BLOCK_CT_DIM, face_r_dim, TEST_NARROW_TILE, num_faces);
                    }
                    const std::uint32_t tile_row_addr = L1_ADDRESS(buffer_A[read_offset]);
#if UNPACK_TILIZE_MAIN && defined(ARCH_BLACKHOLE)
                    for (std::uint32_t j = 0; j < BLOCK_CT_DIM; ++j)
                    {
                        _llk_unpack_tilize_main_(tile_row_addr, j, formats.unpack_A_src, formats.unpack_A_dst, FACE_R_DIM, num_faces, TEST_NARROW_TILE);
                    }
                    read_offset += BLOCK_CT_DIM;
                    continue;
#endif
                    for (std::uint32_t j = 0; j < BLOCK_CT_DIM; ++j)
                    {
                        _llk_unpack_tilize_wrapper_(
                            tile_row_addr, j, formats.unpack_A_src, formats.unpack_A_dst, block_ct_dim, face_r_dim, num_faces, TEST_NARROW_TILE);
                    }
                    if constexpr (REINIT_PER_BLOCK)
                    {
                        _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, num_faces, face_r_dim);
                    }
                    read_offset += BLOCK_CT_DIM;
                }
            }
        }
        PROFILER_SYNC();
    }
    // With REINIT_PER_BLOCK the loop already ran the uninit; PACK_ISOLATE skips the loop.
    if constexpr (!REINIT_PER_BLOCK || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
    {
        _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, num_faces, face_r_dim);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_lib_math_wrappers.h"
#include "llk_lib_unpack_wrappers.h"

using namespace ckernel;

#ifdef ARCH_BLACKHOLE
// The math thread's side of the unpack to dest handshake: the RISC-acknowledged one with the unpack's _llk_unpack_tilize_main_, else the
// default post and take pair
template <>
struct u2d_math_risc_ack<is_fp32_dest_acc_en>
{
    static constexpr bool value = UNPACK_TILIZE_MAIN != 0;
};
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    constexpr std::uint32_t face_r_dim      = TEST_FACE_R_DIM;
    const bool is_int_fpu_en                = false;
    // A narrow tile is a 2x1 grid of faces, which the legacy helper would make 1x2
    const ckernel::TensorShape tensor_shape =
        TEST_NARROW_TILE ? ckernel::make_tensor_shape(face_r_dim, MAX_FACE_C_DIM, MAX_NUM_FACES_R_DIM, 1 /* num_faces_c_dim */)
                         : ckernel::make_tensor_shape_from_legacy(face_r_dim, num_faces);
    LLK_ASSERT(
        NUM_BLOCKS > 0 && NUM_BLOCKS * NUM_TILES_IN_BLOCK >= TILE_CNT && (NUM_BLOCKS - 1) * NUM_TILES_IN_BLOCK < TILE_CNT,
        "Block configuration must cover TILE_CNT with one partial-or-full final block");

    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        // copy srca to dest
        const bool TILIZE = true;
        _llk_math_eltwise_unary_datacopy_init_wrapper_<
            DataCopyType::A2D,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            is_int_fpu_en,
            llk_test_pack_mode_v<false, TILIZE>>(tensor_shape, formats.math);
        _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if constexpr (unpack_to_dest)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
                    {
                        const std::uint32_t block_start      = block * NUM_TILES_IN_BLOCK;
                        const std::uint32_t tiles_this_block = std::min(NUM_TILES_IN_BLOCK, TILE_CNT - block_start);
                        for (std::uint32_t tile = 0; tile < tiles_this_block; ++tile)
                        {
                            // With unpack-to-dest this acknowledges that Dest was consumed;
                            // BroadcastType::NONE makes the wrapper synchronize without copying data.
                            _llk_math_eltwise_unary_datacopy_wrapper_<
                                DataCopyType::A2D,
                                DstSync::SyncHalf,
                                is_fp32_dest_acc_en,
                                BroadcastType::NONE,
                                unpack_to_dest>(tile, formats.math, formats.math, tensor_shape);
                        }
                    }
                }
            }
            else
            {
                // Clear unpack's architecture-specific dvalids without math work:
                // BH emits 1/tile; WH emits 1/face.
                const std::uint32_t num_dvalids = _llk_unpack_tilize_num_dvalids_wrapper_(TILE_CNT, num_faces);
                _perf_math_stream_clear_valid<true /*clear_a*/, true /*clear_b*/, PERF_RUN_TYPE>(LOOP_FACTOR * num_dvalids /*iterations*/);
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
                {
                    const std::uint32_t block_start      = block * NUM_TILES_IN_BLOCK;
                    const std::uint32_t tiles_this_block = std::min(NUM_TILES_IN_BLOCK, TILE_CNT - block_start);
                    _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
                    for (std::uint32_t tile = 0; tile < tiles_this_block; ++tile)
                    {
                        LLK_ASSERT(
                            (tile < get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        _llk_math_eltwise_unary_datacopy_wrapper_<
                            DataCopyType::A2D,
                            DstSync::SyncHalf,
                            is_fp32_dest_acc_en,
                            BroadcastType::NONE,
                            unpack_to_dest>(tile, formats.math, formats.math, tensor_shape);
                    }
                    _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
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

__attribute__((aligned(32))) void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res                          = params.buffer_Res;
    [[maybe_unused]] const std::uint32_t perf_tile_cnt = params.BLOCK_RT_DIM * params.BLOCK_CT_DIM;
#else
    [[maybe_unused]] static constexpr std::uint32_t perf_tile_cnt = TILE_CNT;
#endif
    constexpr std::uint32_t face_r_dim = TEST_FACE_R_DIM;
    static constexpr bool UNTILIZE = false;
    constexpr std::uint32_t tile_c_dim = TEST_NARROW_TILE ? FACE_C_DIM : TILE_C_DIM;
    LLK_ASSERT(
        NUM_BLOCKS > 0 && NUM_BLOCKS * NUM_TILES_IN_BLOCK >= TILE_CNT && (NUM_BLOCKS - 1) * NUM_TILES_IN_BLOCK < TILE_CNT,
        "Block configuration must cover TILE_CNT with one partial-or-full final block");

    {
        START_PERF_MEASURE("INIT")
        static constexpr bool TILIZE = true;
        const bool is_8bit_format    = _llk_pack_skip_bh_tilize_workaround_wrapper_(formats.unpack_A_src);
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, llk_test_pack_mode_v<UNTILIZE, false>>(
            formats.pack_src,
            formats.pack_dst,
            16 * 16 * (TEST_NARROW_TILE ? 2 : 4) /* tile_size */,
            face_r_dim,
            tile_c_dim,
            num_faces,
            false /* partial_face */,
            TEST_NARROW_TILE);
        _llk_pack_init_with_src_wrapper_<llk_unpack_tilize_sweep_pack_cfg_mode_v<UNTILIZE, TILIZE>, false /* zero_output */>(
            formats.pack_src,
            formats.pack_dst,
            face_r_dim,
            tile_c_dim,
            num_faces,
            false /* partial_face */,
            TEST_NARROW_TILE,
            1 /* num_tiles */,
            is_8bit_format /* skip_bh_tilize_workaround */);
        _llk_pack_dest_init_wrapper_<DstSync::SyncHalf, is_fp32_dest_acc_en, llk_test_pack_mode_v<UNTILIZE, false>>(FACE_R_DIM, TEST_NARROW_TILE);
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // Keep PACK_ISOLATE focused on pack work and preserve stable perf comparisons.
            static constexpr std::uint32_t max_tiles_dest = get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>();
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t tile = 0; tile < perf_tile_cnt; ++tile)
                {
                    const std::uint32_t tile_index = tile % max_tiles_dest;
                    _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, pack_exec_mode_v<UNTILIZE>>(tile_index, L1_ADDRESS(buffer_Res[tile]));
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE != PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; ++block)
                {
                    const std::uint32_t block_start      = block * NUM_TILES_IN_BLOCK;
                    const std::uint32_t tiles_this_block = std::min(NUM_TILES_IN_BLOCK, TILE_CNT - block_start);
                    _llk_packer_wait_for_math_done_();
                    for (std::uint32_t tile = 0; tile < tiles_this_block; ++tile)
                    {
                        LLK_ASSERT(
                            (tile < get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "Block tile index exceeds maximum destination tiles");
                        _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, pack_exec_mode_v<UNTILIZE>>(tile, L1_ADDRESS(buffer_Res[block_start + tile]));
                    }
                    _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
