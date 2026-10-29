// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "llk_defs.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_template.h"
#include "llk_lib_unpack_wrappers.h"
#include "llk_unpack_common.h"
#include "params.h"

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
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, params.num_faces),
        ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, params.num_faces));
    _llk_unpack_configure_stoch_rnd_<STOCHASTIC_RND>();

    const std::uint32_t num_faces = params.num_faces;
    // A narrow tile is one face wide: 32x16 (2x1 faces) or 16x16 (one face). The legacy helper would make 2 faces 1x2.
    const ckernel::TensorShape tensor_shape = params.NARROW_TILE
                                                  ? ckernel::make_tensor_shape(FACE_R_DIM, ckernel::MAX_FACE_C_DIM, num_faces, 1 /* num_faces_c_dim */)
                                                  : ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    // Initialize tilize unpacker
    _llk_unpack_tilize_init_wrapper_(formats.unpack_A_src, formats.unpack_A_dst, params.BLOCK_CT_DIM, tensor_shape);

    std::uint32_t read_offset = 0;

    const std::uint32_t block_ct_dim = _llk_unpack_tilize_block_ct_dim_wrapper_(params.BLOCK_CT_DIM);

    // Main tilize loop - handle different tile configurations
    for (std::uint32_t row = 0; row < params.BLOCK_RT_DIM; ++row)
    {
        std::uint32_t tile_row_addr = L1_ADDRESS(params.buffer_A[read_offset]);
        for (std::uint32_t col = 0; col < params.BLOCK_CT_DIM; ++col)
        {
            _llk_unpack_tilize_wrapper_(tile_row_addr, col, formats.unpack_A_src, formats.unpack_A_dst, block_ct_dim, tensor_shape);
        }
        read_offset += params.BLOCK_CT_DIM;
    }
    _llk_unpack_tilize_uninit_wrapper_(formats.unpack_A_dst, tensor_shape);
}

#endif

static constexpr bool TILIZE = true;

#ifdef LLK_TRISC_MATH

#include "llk_lib_math_wrappers.h"
#include "params.h"

using namespace ckernel;
const bool is_int_fpu_en = false;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    // A narrow tile is one face wide: 32x16 (2x1 faces) or 16x16 (one face). The legacy helper would make 2 faces 1x2.
    const ckernel::TensorShape tensor_shape = params.NARROW_TILE
                                                  ? ckernel::make_tensor_shape(FACE_R_DIM, MAX_FACE_C_DIM, params.num_faces, 1 /* num_faces_c_dim */)
                                                  : ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, params.num_faces);
    // Copy srca to dest with tilize flag
    _llk_math_eltwise_unary_datacopy_init_wrapper_<
        DataCopyType::A2D,
        is_fp32_dest_acc_en,
        BroadcastType::NONE,
        is_int_fpu_en,
        llk_test_pack_mode_v<false, TILIZE>>(tensor_shape, formats.math);

    _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
    for (int block = 0; block < params.NUM_BLOCKS; ++block)
    {
        _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
        for (std::uint32_t tile = 0; tile < params.NUM_TILES_IN_BLOCK; ++tile)
        {
            _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, DstSync::SyncHalf, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
                tile, formats.math, formats.math, tensor_shape);
        }
        _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
    }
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
    static constexpr bool UNTILIZE  = false;
    const std::uint32_t DATUM_COUNT = 16 * 16 * params.num_faces;
    const std::uint32_t tile_c_dim  = params.NARROW_TILE ? FACE_C_DIM : TILE_C_DIM;

    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, llk_unpack_tilize_sweep_pack_cfg_mode_v<UNTILIZE, TILIZE>>(
        formats.pack_src, formats.pack_dst, DATUM_COUNT, FACE_R_DIM, tile_c_dim, params.num_faces, false /* partial_face */, params.NARROW_TILE);
    _llk_pack_init_wrapper_<llk_unpack_tilize_sweep_pack_cfg_mode_v<UNTILIZE, TILIZE>, false /* zero_output */>(
        formats.pack_dst, FACE_R_DIM, tile_c_dim, params.num_faces, false /* partial_face */, params.NARROW_TILE);
    _llk_pack_dest_init_wrapper_<DstSync::SyncHalf, is_fp32_dest_acc_en, llk_unpack_tilize_sweep_pack_cfg_mode_v<UNTILIZE, TILIZE>>(
        FACE_R_DIM, params.NARROW_TILE);

    for (int block = 0; block < params.NUM_BLOCKS; ++block)
    {
        _llk_packer_wait_for_math_done_();
        for (std::uint32_t tile = 0; tile < params.NUM_TILES_IN_BLOCK; ++tile)
        {
            const std::uint32_t result_tile = block * params.NUM_TILES_IN_BLOCK + tile;
            _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, pack_exec_mode_v<UNTILIZE>>(tile, L1_ADDRESS(params.buffer_Res[result_tile]));
        }
        _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
    }
}

#endif
