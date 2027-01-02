// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

// Globals required by the test framework.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// The test harness passes the shard height as BLOCK_RT_DIM. The merge below combines exactly two states.
constexpr std::uint32_t TILES_PER_SHARD = BLOCK_RT_DIM;
constexpr std::uint32_t SHARDS          = FULL_RT_DIM / TILES_PER_SHARD;
static_assert(SHARDS == 2);

// Full FP32 DST holds the input tiles, a mean/M2 pair and two compact shard states.
constexpr std::uint32_t RESULT_TILES = 2;
constexpr std::uint32_t MEAN_DST     = FULL_RT_DIM;
constexpr std::uint32_t COMPACT_DST  = MEAN_DST + RESULT_TILES;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src,
        formats.unpack_B_src,
        formats.unpack_A_dst,
        formats.unpack_B_dst,
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, TILE_NUM_FACES),
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, TILE_NUM_FACES));

    _llk_unpack_A_init_<BroadcastType::NONE, false /*acc_to_dest*/, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, ckernel::DEFAULT_TENSOR_SHAPE, formats.unpack_A_src, formats.unpack_A_dst);

    for (std::uint32_t tile = 0; tile < FULL_RT_DIM; ++tile)
    {
        _llk_unpack_A_<BroadcastType::NONE, false /*acc_to_dest*/, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
            L1_ADDRESS(params.buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "ckernel_sfpu.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_welfords_sfpu.h"
#include "llk_math_welfords_sfpu_params.h"

using namespace ckernel;
using namespace ckernel::sfpu;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();

    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false /* is_int_fpu_en */, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, formats.math);

    _llk_math_wait_for_dest_available_<dest_sync>();
    for (std::uint32_t tile = 0; tile < FULL_RT_DIM; ++tile)
    {
        _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
            tile, formats.math, formats.math);
    }
    _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, unpack_to_dest>();

    // Unpack full tiles, but exclude the padding in both passes.
    constexpr float count = TILES_PER_SHARD * in0_tile_r_dim;
    _llk_math_two_pass_sfpu_init_();
    for (std::uint32_t shard = 0; shard < SHARDS; ++shard)
    {
        const auto first_tile = shard * TILES_PER_SHARD;
        // Both shards use the first input row as their anchor. Its own shifted contribution is zero.
        _llk_math_welfords_sfpu_params_(
            _two_pass_update_shifted_rows_<false /*accumulate_m2*/, true /*initialize_anchor*/, true /*dual_accumulator*/>,
            0 /*dst_index0*/,
            0u /*start_row*/,
            1u /*num_rows*/);

        // One tile per block forces the spill and reload in both passes. MEAN_DST is free until the merge.
        for (std::uint32_t block = 0; block < TILES_PER_SHARD; ++block)
        {
            _llk_math_welfords_sfpu_params_(
                _two_pass_update_shifted_rows_<false /*accumulate_m2*/, false /*initialize_anchor*/, true /*dual_accumulator*/>,
                first_tile + block,
                0u /*start_row*/,
                in0_tile_r_dim);
            _llk_math_welfords_sfpu_params_(_two_pass_fold_accumulator_block_, MEAN_DST, block == 0, block + 1 == TILES_PER_SHARD);
        }
        _llk_math_welfords_sfpu_params_(_two_pass_finish_mean_offset_, 0 /*dst_index0*/, __builtin_bit_cast(std::uint32_t, 1.0f / count));
        for (std::uint32_t block = 0; block < TILES_PER_SHARD; ++block)
        {
            _llk_math_welfords_sfpu_params_(_two_pass_accumulate_anchored_m2_tile_, first_tile + block, in0_tile_r_dim);
            _llk_math_welfords_sfpu_params_(_two_pass_fold_accumulator_block_, MEAN_DST, block == 0, block + 1 == TILES_PER_SHARD);
        }
        _llk_math_welfords_sfpu_params_(_two_pass_store_mean_m2_to_dst_<false /*dual_m2*/, true /*compact*/>, COMPACT_DST + shard);
    }

    _llk_math_welfords_sfpu_params_(_two_pass_load_compact_state_, COMPACT_DST);
    _llk_math_welfords_sfpu_params_(_two_pass_store_mean_m2_to_dst_<false /*dual_m2*/>, MEAN_DST);
    _llk_math_welfords_sfpu_params_(_two_pass_load_compact_state_, COMPACT_DST + 1);
    _llk_math_welfords_sfpu_params_(
        _two_pass_combine_block_to_dst_<false /*dual_m2*/>,
        MEAN_DST,
        __builtin_bit_cast(std::uint32_t, 1.0f / (SHARDS * count)),
        __builtin_bit_cast(std::uint32_t, count));

    // Use a unit scale to read M2 before variance normalization can flush the small-delta case.
    _llk_math_welfords_sfpu_params_(_two_pass_store_mean_var_to_dst_row_<false /*dual_m2*/>, MEAN_DST, __builtin_bit_cast(std::uint32_t, 1.0f));
    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, FACE_R_DIM * FACE_C_DIM * TILE_NUM_FACES);
    _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, TILE_NUM_FACES));
    _llk_pack_dest_init_wrapper_<dest_sync, is_fp32_dest_acc_en, PackMode::Default>();

    _llk_packer_wait_for_math_done_();
    for (std::uint32_t tile = 0; tile < RESULT_TILES; ++tile)
    {
        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(MEAN_DST + tile, L1_ADDRESS(params.buffer_Res[tile]));
    }
    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
}

#endif
