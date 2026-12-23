
// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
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

// params.h carries the driver's flags (build.h), which the #ifdef below reads: it has to come first
#include "params.h"

// DATACOPY_NEIGHBOURS (driver template flag): each DEST section is first filled from buffer_B, then the block overwrites its range
#define DATACOPY_SECTION_TILES (ckernel::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, ckernel::DstTileShape::Tile32x32>())

#ifdef LLK_TRISC_UNPACK

#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"
#include "params.h"

// DATACOPY_TILIZE_FIRST (driver template): after the operand's configure a tilize init and uninit run before the datacopy init, with no srcA reconfig.
// 1: the tilize init gets Float16_b, 2: it gets the operand's format. The uninit gets the operand's dst format in both.
#ifndef DATACOPY_TILIZE_FIRST
#define DATACOPY_TILIZE_FIRST 0
#endif
// DATACOPY_Z_STRIDE_PER_TILE (driver template): the unpack to dest keeps the per-tile srcA Z stride rewrite (Blackhole only)
#ifndef DATACOPY_Z_STRIDE_PER_TILE
#define DATACOPY_Z_STRIDE_PER_TILE 0
#endif
// DATACOPY_RECONFIG_FROM_16B (driver template): srcA is configured for Float16_b and reconfigured to the operand's format
#ifndef DATACOPY_RECONFIG_FROM_16B
#define DATACOPY_RECONFIG_FROM_16B 0
#endif
// DATACOPY_EARLY_POLL (driver flag): _llk_unpack_A_ reads the context semaphore early; DATACOPY_MATH_RISC_ACK (driver flag): the math thread takes its
// MATH_DONE post back itself (main's handshake), with unpack_to_dest waiting on UNPACK_TO_DEST; the two threads must agree
#ifndef DATACOPY_EARLY_POLL
#define DATACOPY_EARLY_POLL 0
#endif
#ifndef DATACOPY_MATH_RISC_ACK
#define DATACOPY_MATH_RISC_ACK 0
#endif
#ifdef ARCH_BLACKHOLE
#define DATACOPY_UNPACK_ARGS , DATACOPY_Z_STRIDE_PER_TILE != 0, DATACOPY_MATH_RISC_ACK != 0, DATACOPY_EARLY_POLL != 0
#else
#define DATACOPY_UNPACK_ARGS
#endif

// UNPACK_BLOCK (driver template): one _llk_unpack_A_block_ call per DEST block instead of one _llk_unpack_A_ per tile (Blackhole only)
#ifndef UNPACK_BLOCK
#define UNPACK_BLOCK 0
#endif
// DATACOPY_TILES_BACK_TO_BACK (driver template): the block's tiles are uncompressed and back to back in L1
#ifndef DATACOPY_TILES_BACK_TO_BACK
#define DATACOPY_TILES_BACK_TO_BACK 0
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                = params.buffer_A;
    [[maybe_unused]] const Operand& buffer_B = params.buffer_B;
#endif
    const std::uint32_t num_tiles           = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(tilize_en, num_tiles, num_faces);

    static_assert(!(REINIT_PER_TILE && tilize_en), "per-tile init reissue covers the unpack_A copy only");
    const auto unpack_A_init = [&]()
    {
        _llk_unpack_A_init_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */,
            0 /* within_face_16x16_transpose */,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            formats.unpack_A_src,
            formats.unpack_A_dst);
    };
    {
        START_PERF_MEASURE("INIT")
#if DATACOPY_TILIZE_FIRST
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);
        // The tilize init writes the srcA Z stride of its dst format; the uninit restores the canonical stride of the operand's dst format
        // that the default path (z_stride_per_tile false) relies on
        const std::uint32_t tilize_first_format = DATACOPY_TILIZE_FIRST == 1 ? static_cast<std::uint32_t>(DataFormat::Float16_b) : formats.unpack_A_src;
        _llk_unpack_tilize_init_wrapper_(tilize_first_format, tilize_first_format, BLOCK_CT_DIM, FACE_R_DIM, false /* narrow_tile */, num_faces);
        _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, num_faces);
#elif DATACOPY_RECONFIG_FROM_16B
        // The srcA reconfig to a 32-bit format writes the canonical Z stride that the default path (z_stride_per_tile false) relies on
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            static_cast<std::uint32_t>(DataFormat::Float16_b),
            formats.unpack_B_src,
            static_cast<std::uint32_t>(DataFormat::Float16_b),
            formats.unpack_B_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            num_faces,
            num_faces);
        _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, p_dim_stride_target::IGNORE>(
            formats.unpack_A_src, formats.unpack_A_dst, num_faces * 64 /* 16-byte words of a 32-bit tile */);
#else
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);
#endif
        // The op init production reissues on every copy_tile_init / tilize_init, after the one-off hw_configure.
        if constexpr (!tilize_en)
        {
            unpack_A_init();
        }
        else
        {
            _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, BLOCK_CT_DIM, FACE_R_DIM, false /* narrow_tile */, num_faces);
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // MATH_ISOLATE must fake the dvalids unpack would post. Blackhole tilize
            // always posts SrcB (UNP_ZEROSRC) per tile regardless of dest acc;
            // non-tilize unpack_A posts SrcB only for FP32 dest acc. Leaving unpack
            // idle here deadlocks math.
            if constexpr (!unpack_to_dest)
            {
                _perf_unpack_stream_set_valid</* src A */ true, /* src B */ tilize_en || is_fp32_dest_acc_en, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                if constexpr (!tilize_en)
                {
#if UNPACK_BLOCK && defined(ARCH_BLACKHOLE)
                    // DATACOPY_PAGE_TWO_TILES (driver template): the CB pages are two tiles long, so the block steps two tiles of L1 per tile
#ifdef DATACOPY_PAGE_TWO_TILES
                    constexpr std::uint32_t page_tiles = 2;
#else
                    constexpr std::uint32_t page_tiles = 1;
#endif
                    const std::uint32_t tile_stride_16B = page_tiles * ((buffer_A[1] - buffer_A[0]) >> 4);
                    for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                    {
#ifdef DATACOPY_NEIGHBOURS
                        for (std::uint32_t section_tile = 0; section_tile < DATACOPY_SECTION_TILES; ++section_tile)
                        {
                            _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest DATACOPY_UNPACK_ARGS>(
                                L1_ADDRESS(buffer_B[block_num * DATACOPY_SECTION_TILES + section_tile]), formats.unpack_A_src, formats.unpack_A_dst);
                        }
#endif
                        _llk_unpack_A_block_<
                            is_fp32_dest_acc_en,
                            BroadcastType::NONE,
                            false,
                            EltwiseBinaryReuseDestType::NONE,
                            unpack_to_dest,
                            DATACOPY_TILES_BACK_TO_BACK != 0,
                            false /*math_risc_ack*/>(
                            L1_ADDRESS(buffer_A[block_num * NUM_TILES_IN_BLOCK * page_tiles]),
                            NUM_TILES_IN_BLOCK,
                            tile_stride_16B,
                            formats.unpack_A_src,
                            formats.unpack_A_dst,
                            num_faces);
                    }
#else
                    for (std::uint32_t i = 0; i < num_tiles; ++i)
                    {
                        if constexpr (REINIT_PER_TILE)
                        {
                            unpack_A_init();
                        }
                        _llk_unpack_A_<BroadcastType::NONE, false, EltwiseBinaryReuseDestType::NONE, unpack_to_dest DATACOPY_UNPACK_ARGS>(
                            L1_ADDRESS(buffer_A[i]), formats.unpack_A_src, formats.unpack_A_dst);
                    }
#endif
                }
                else
                {
                    for (std::uint32_t i = 0; i < BLOCK_RT_DIM; i++)
                    {
                        const std::uint32_t read_offset = i * BLOCK_CT_DIM;
                        for (std::uint32_t j = 0; j < BLOCK_CT_DIM; j++)
                        {
                            _llk_unpack_tilize_wrapper_(
                                L1_ADDRESS(buffer_A[read_offset]),
                                j,
                                formats.unpack_A_src,
                                formats.unpack_A_dst,
                                0 /* block_ct_dim */,
                                FACE_R_DIM,
                                num_faces,
                                false /* narrow_tile */);
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    if constexpr (tilize_en)
    {
        _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, num_faces);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#ifdef FORMAT_INT32
const bool is_int_fpu_en = true;
#else
const bool is_int_fpu_en = false;
#endif

#include "llk_lib_math_wrappers.h"
#include "llk_lib_unpack_wrappers.h"
#include "params.h"

using namespace ckernel;

#ifndef DATACOPY_MATH_RISC_ACK
#define DATACOPY_MATH_RISC_ACK 0
#endif
#if defined(ARCH_BLACKHOLE)
template <>
struct u2d_math_risc_ack<is_fp32_dest_acc_en>
{
    static constexpr bool value = DATACOPY_MATH_RISC_ACK != 0;
};
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const int DST_INDEX                    = params.DST_INDEX;
#endif
    const std::uint32_t num_tiles           = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(tilize_en, num_tiles, num_faces);

    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    const auto datacopy_init = [&]()
    {
        _llk_math_eltwise_unary_datacopy_init_wrapper_<
            DataCopyType::A2D,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            is_int_fpu_en,
            llk_test_pack_mode_v<false, tilize_en>>(tensor_shape, formats.math);
        if constexpr (!tilize_en)
        {
            // copy_tile_init also sets the Src zero flag from the CB's unpack dst format; tilize_init does not.
            math::_configure_copy_zero_flag_state_(formats.unpack_A_dst);
        }
    };
    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        static_assert(!(PRESERVE_ZERO_FLAG_FIRST && tilize_en), "only the copy init sets the zero flag; tilize_init does not");
        if constexpr (PRESERVE_ZERO_FLAG_FIRST)
        {
            // Leave the Src zero flag at preserve, as transpose_dest or the reduce mov phase would, so the copy init
            // must flush it: otherwise an fp8 zero reads back as 2^-15 in fp32 Dest.
            math::_configure_preserve_zero_flag_state_();
        }
        datacopy_init();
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
                    for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                    {
#if UNPACK_BLOCK && defined(ARCH_BLACKHOLE)
                        _llk_math_eltwise_unary_datacopy_block_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            DST_INDEX, NUM_TILES_IN_BLOCK, formats.math, formats.math, num_faces);
#else
                        for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                        {
                            if constexpr (REINIT_PER_TILE)
                            {
                                datacopy_init();
                            }
                            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                DST_INDEX + tile_num, formats.math, formats.math, tensor_shape);
                        }
#endif
                    }
                }
            }
            else
            {
                _perf_math_stream_clear_valid</* src A */ true, /* src B */ true, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Unpack-to-dest fills dest in unpack; math has no source consumer
            // and must not wait on unpack dvalids, so its per-tile reinit
            // variant times the reissued init alone.
            if constexpr (!unpack_to_dest || REINIT_PER_TILE)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                    {
                        for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                        {
                            LLK_ASSERT(
                                (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                "tile_num exceeds max dest tiles");
                            if constexpr (REINIT_PER_TILE)
                            {
                                datacopy_init();
                            }
                            if constexpr (!unpack_to_dest)
                            {
                                _llk_math_eltwise_unary_datacopy_wrapper_<
                                    DataCopyType::A2D,
                                    dest_sync,
                                    is_fp32_dest_acc_en,
                                    BroadcastType::NONE,
                                    unpack_to_dest>(DST_INDEX + tile_num, formats.math, formats.math, tensor_shape);
                            }
                        }
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
#ifdef DATACOPY_NEIGHBOURS
                    for (std::uint32_t section_tile = 0; section_tile < DATACOPY_SECTION_TILES; ++section_tile)
                    {
                        _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            section_tile, formats.math, formats.math, tensor_shape);
                    }
#endif
#if UNPACK_BLOCK && defined(ARCH_BLACKHOLE)
                    if constexpr (unpack_to_dest)
                    {
                        _llk_math_eltwise_unary_datacopy_block_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                            DST_INDEX, NUM_TILES_IN_BLOCK, formats.math, formats.math, num_faces);
                    }
                    else
#endif
                    {
                        for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                        {
                            LLK_ASSERT(
                                (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                "tile_num exceeds max dest tiles");
                            if constexpr (REINIT_PER_TILE)
                            {
                                datacopy_init();
                            }
                            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                                DST_INDEX + tile_num, formats.math, formats.math, tensor_shape);
                        }
                    }
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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

// DATACOPY_PACK_BLOCK (driver template): one block pack per DEST block under the block unpack (Blackhole only)
#ifndef DATACOPY_PACK_BLOCK
#define DATACOPY_PACK_BLOCK 0
#endif

#if DATACOPY_PACK_BLOCK && defined(ARCH_BLACKHOLE)
template <typename Res>
inline void pack_dest_block(
    const std::uint32_t pack_dst,
    const std::uint32_t dst_index,
    const Res& buffer_Res,
    const std::uint32_t first,
    const std::uint32_t num_tiles,
    const std::uint32_t num_faces)
{
    // Block-float outputs and tiles of fewer than four faces close every tile
    if (IS_BFP_FORMAT(pack_dst) || num_faces != 4)
    {
        _llk_pack_block_closed_<dest_sync, is_fp32_dest_acc_en>(
            dst_index, L1_ADDRESS(buffer_Res[first]), num_tiles, (L1_ADDRESS(buffer_Res[first + 1]) - L1_ADDRESS(buffer_Res[first])) << 4, num_faces);
    }
    else
    {
        _llk_pack_block_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(dst_index, L1_ADDRESS(buffer_Res[first]), num_tiles);
    }
}
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const int DST_INDEX                    = params.DST_INDEX;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, llk_test_pack_mode_v<false, tilize_en>>(
            formats.pack_src, formats.pack_dst, 16 * 16 * 4 /* tile_size */, FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_init_wrapper_<llk_test_pack_mode_v<false, tilize_en>, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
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
                for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                {
#if DATACOPY_PACK_BLOCK && defined(ARCH_BLACKHOLE)
                    pack_dest_block(formats.pack_dst, DST_INDEX, buffer_Res, block_num * NUM_TILES_IN_BLOCK, NUM_TILES_IN_BLOCK, num_faces);
#else
                    for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                    {
                        LLK_ASSERT(
                            (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "tile_num exceeds max dest tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                            DST_INDEX + tile_num, L1_ADDRESS(buffer_Res[block_num * NUM_TILES_IN_BLOCK + tile_num]));
                    }
#endif
                    // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block_num = 0; block_num < NUM_BLOCKS; ++block_num)
                {
                    _llk_packer_wait_for_math_done_();
#ifdef DATACOPY_NEIGHBOURS
                    // the whole section: the block's range and the tiles around it
                    for (std::uint32_t section_tile = 0; section_tile < DATACOPY_SECTION_TILES; ++section_tile)
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                            section_tile, L1_ADDRESS(buffer_Res[block_num * DATACOPY_SECTION_TILES + section_tile]));
                    }
#else
#if DATACOPY_PACK_BLOCK && defined(ARCH_BLACKHOLE)
                    pack_dest_block(formats.pack_dst, DST_INDEX, buffer_Res, block_num * NUM_TILES_IN_BLOCK, NUM_TILES_IN_BLOCK, num_faces);
#else
                    for (std::uint32_t tile_num = 0; tile_num < NUM_TILES_IN_BLOCK; ++tile_num)
                    {
                        LLK_ASSERT(
                            (DST_INDEX + tile_num < get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                            "tile_num exceeds max dest tiles");
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                            DST_INDEX + tile_num, L1_ADDRESS(buffer_Res[block_num * NUM_TILES_IN_BLOCK + tile_num]));
                    }
#endif
#endif
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
