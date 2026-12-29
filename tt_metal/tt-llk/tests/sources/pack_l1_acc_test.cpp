// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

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

#ifdef LLK_TRISC_UNPACK

#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

// Set at init: rebuilding the shape from the runtime num_faces on every tile-loop pass costs ~5 cycles a pass on Blackhole.
std::uint8_t tilize_num_faces_r_dim = ckernel::MAX_NUM_FACES_R_DIM;

// The tilize tile is always 32 wide here. A constant face-column count lets the Blackhole narrow (32x16)
// tilize path fold away in the tile loop; a runtime one costs ~12 cycles a tile.
inline ckernel::TensorShape tilize_tensor_shape()
{
    return ckernel::make_tensor_shape(FACE_R_DIM, ckernel::MAX_FACE_C_DIM, tilize_num_faces_r_dim, ckernel::MAX_NUM_FACES_C_DIM);
}

void unpack_dest_bank_init(const FormatConfig& formats, std::uint32_t num_faces, std::uint32_t block_ct_dim)
{
    if constexpr (!tilize_en)
    {
        _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            0 /* transpose_of_faces */,
            0 /* within_face_16x16_transpose */,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            formats.unpack_A_src,
            formats.unpack_A_dst);
    }
    else
    {
        tilize_num_faces_r_dim = num_faces / ckernel::MAX_NUM_FACES_C_DIM;
        _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, block_ct_dim, tilize_tensor_shape());
    }
}

void unpack_dest_bank_tiles(
    const Operand& buffer_A, const FormatConfig& formats, std::uint32_t num_tiles, std::uint32_t block_rt_dim, std::uint32_t block_ct_dim)
{
    if constexpr (!tilize_en)
    {
        for (std::uint32_t tile = 0; tile < num_tiles; ++tile)
        {
            _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
                L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
        }
    }
    else
    {
        for (std::uint32_t row = 0; row < block_rt_dim; ++row)
        {
            const std::uint32_t read_offset = row * block_ct_dim;
            for (std::uint32_t column = 0; column < block_ct_dim; ++column)
            {
                _llk_unpack_tilize_wrapper_(
                    L1_ADDRESS(buffer_A[read_offset]), column, formats.unpack_A_src, formats.unpack_A_dst, block_ct_dim, tilize_tensor_shape());
            }
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces          = params.num_faces;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t block_rt_dim       = params.BLOCK_RT_DIM;
    const std::uint32_t block_ct_dim       = params.BLOCK_CT_DIM;
    const Operand& buffer_A                = params.buffer_A;
#else
    constexpr std::uint32_t block_rt_dim = BLOCK_RT_DIM;
    constexpr std::uint32_t block_ct_dim = BLOCK_CT_DIM;
#endif
    const std::uint32_t num_tiles           = NUM_TILES_IN_BLOCK * NUM_BLOCKS;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(tilize_en, num_tiles, num_faces);

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces));
        unpack_dest_bank_init(formats, num_faces, block_ct_dim);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Stand in for the dvalids unpack posts: Blackhole tilize posts SrcB per tile,
            // unpack_A posts SrcB only with FP32 dest. Unpack-to-dest posts none.
            if constexpr (!unpack_to_dest)
            {
                _perf_unpack_stream_set_valid<true /* set_a */, tilize_en || is_fp32_dest_acc_en /* set_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                unpack_dest_bank_tiles(buffer_A, formats, num_tiles, block_rt_dim, block_ct_dim);
            }
        }
        PROFILER_SYNC();
    }
    if constexpr (tilize_en)
    {
        _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces));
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

using namespace ckernel;

void math_dest_bank_block(const FormatConfig& formats, int dst_index, std::uint32_t num_tiles_in_block, const ckernel::TensorShape& tensor_shape)
{
    for (std::uint32_t tile = 0; tile < num_tiles_in_block; ++tile)
    {
        LLK_ASSERT((dst_index + tile < get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()), "tile exceeds max dest tiles");
        _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, DstSync::SyncHalf, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
            dst_index + tile, formats.math, formats.math, tensor_shape);
    }
}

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
    const std::uint32_t num_tiles           = NUM_TILES_IN_BLOCK * NUM_BLOCKS;
    const std::uint32_t src_handshake_iters = LOOP_FACTOR * _perf_src_handshake_iters_(tilize_en, num_tiles, num_faces);
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    {
        START_PERF_MEASURE("INIT")
        _llk_math_eltwise_unary_datacopy_init_wrapper_<
            DataCopyType::A2D,
            is_fp32_dest_acc_en,
            BroadcastType::NONE,
            is_int_fpu_en,
            llk_test_pack_mode_v<false /* untilize */, tilize_en>>(tensor_shape, formats.math);
        _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Unpack-to-dest has no source handshake, so math keeps its own copies and only drops the Dest sync.
            if constexpr (unpack_to_dest)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (int block = 0; block < NUM_BLOCKS; ++block)
                    {
                        math_dest_bank_block(formats, DST_INDEX, NUM_TILES_IN_BLOCK, tensor_shape);
                    }
                }
            }
            else
            {
                _perf_math_stream_clear_valid<true /* clear_a */, true /* clear_b */, PERF_RUN_TYPE>(src_handshake_iters);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Unpack-to-dest fills Dest in unpack; math has no source to consume.
            if constexpr (!unpack_to_dest)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
                {
                    for (int block = 0; block < NUM_BLOCKS; ++block)
                    {
                        math_dest_bank_block(formats, DST_INDEX, NUM_TILES_IN_BLOCK, tensor_shape);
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
                    math_dest_bank_block(formats, DST_INDEX, NUM_TILES_IN_BLOCK, tensor_shape);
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

constexpr bool same_tile = L1_ACC_DST == PackL1AccDst::SameTile;

// Tilize packs only 32x32 tiles. A constant face-column count lets the Blackhole Tilize pack init drop its
// narrow-tile fallback check, as the constant tile width did before TensorShape.
inline ckernel::TensorShape pack_tensor_shape(const std::uint32_t num_faces)
{
    if constexpr (tilize_en)
    {
        return ckernel::make_tensor_shape(FACE_R_DIM, ckernel::MAX_FACE_C_DIM, num_faces / ckernel::MAX_NUM_FACES_C_DIM, ckernel::MAX_NUM_FACES_C_DIM);
    }
    return ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);
}

// The multi-tile pack MOP supports only full 4-face tiles (LLK_ASSERT in _llk_pack_mop_config_), the
// Blackhole tilize MOP handles one tile per invocation, and same-tile mode writes one L1 address. All
// three pack one tile per call instead.
inline bool pack_one_tile_per_call(std::uint32_t num_faces)
{
    return tilize_en || same_tile || num_faces != 4;
}

void pack_dest_bank_block(const Operand& buffer_Res, int dst_index, int block, std::uint32_t num_tiles_in_block, std::uint32_t num_faces)
{
    if constexpr (same_tile)
    {
        // SDPA's reduce sequence: the first tile overwrites L1 tile `block`, the rest accumulate into it.
        _llk_pack_reconfig_l1_acc_(0 /* enable */);
        for (std::uint32_t tile = 0; tile < num_tiles_in_block; ++tile)
        {
            LLK_ASSERT(
                (dst_index + tile < ckernel::get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::DstTileShape::Tile32x32>()),
                "tile exceeds max dest tiles");
            if (tile == 1)
            {
                _llk_pack_reconfig_l1_acc_(1 /* enable */);
            }
            _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(dst_index + tile, L1_ADDRESS(buffer_Res[block]));
        }
    }
    else if (pack_one_tile_per_call(num_faces))
    {
        for (std::uint32_t tile = 0; tile < num_tiles_in_block; ++tile)
        {
            LLK_ASSERT(
                (dst_index + tile < ckernel::get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::DstTileShape::Tile32x32>()),
                "tile exceeds max dest tiles");
            _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                dst_index + tile, L1_ADDRESS(buffer_Res[block * num_tiles_in_block + tile]));
        }
    }
    else
    {
        _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(dst_index, L1_ADDRESS(buffer_Res[block * num_tiles_in_block]));
    }
}

// PackReconfig::L1Acc: one pass over the blocks is one conv2d K loop (pack_reconfig_l1_acc before every
// block, reset to 0 after it). Block 0 overwrites L1, later blocks accumulate onto it when L1_ACC is set.
inline void pack_l1_acc_block_reconfig(int block, int l1_acc)
{
    if constexpr (PACK_RECONFIG == PackReconfig::L1Acc)
    {
        _llk_pack_reconfig_l1_acc_(block == 0 ? 0 /* enable */ : l1_acc);
    }
}

inline void pack_l1_acc_reset()
{
    if constexpr (PACK_RECONFIG == PackReconfig::L1Acc)
    {
        _llk_pack_reconfig_l1_acc_(0 /* enable */);
    }
}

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
    const int L1_ACC                       = params.L1_ACC;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
#ifndef ARCH_BLACKHOLE
    (void)L1_ACC;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, llk_test_pack_mode_v<false /* untilize */, tilize_en>>(
            formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * num_faces /* tile_size */, pack_tensor_shape(num_faces));
        _llk_pack_init_with_src_wrapper_<llk_test_pack_mode_v<false /* untilize */, tilize_en>, false /* zero_output */>(
            formats.pack_src,
            formats.pack_dst,
            pack_tensor_shape(num_faces),
            false /* partial_face */,
            pack_one_tile_per_call(num_faces) ? 1 : NUM_TILES_IN_BLOCK /* num_tiles */);
        _llk_pack_dest_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_pack_reconfig_l1_acc_(L1_ACC);
        PROFILER_SYNC();
    }
    {
        static_assert(PACK_RECONFIG == PackReconfig::No || PACK_RECONFIG == PackReconfig::L1Acc, "This kernel times only the L1 accumulation reconfiguration");
        static_assert(!(same_tile && PACK_RECONFIG == PackReconfig::L1Acc), "Same-tile mode already toggles L1 accumulation in every block");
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
                    pack_l1_acc_block_reconfig(block, L1_ACC);
                    pack_dest_bank_block(buffer_Res, DST_INDEX, block, NUM_TILES_IN_BLOCK, num_faces);
                    // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                    }
                }
                pack_l1_acc_reset();
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    _llk_packer_wait_for_math_done_();
                    pack_l1_acc_block_reconfig(block, L1_ACC);
                    pack_dest_bank_block(buffer_Res, DST_INDEX, block, NUM_TILES_IN_BLOCK, num_faces);
                    _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                }
                pack_l1_acc_reset();
            }
        }
        PROFILER_SYNC();
    }
}

#endif
