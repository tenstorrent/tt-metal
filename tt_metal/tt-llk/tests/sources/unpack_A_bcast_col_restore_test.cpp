// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A broadcast (BROADCAST_TYPE: column, row or scalar) with unpack to dest runs under the math DEST offset of the broadcast tile (dst_index << 6 plus
// the bank base). A plain unpack to dest copy that follows in the same section is exact after it. Per section (full sync, 32-bit DEST: 8 tiles), from
// DEST tile 4: for each pair, the broadcast of a tile of A to slot 4 + 2 * pair, then a plain copy of a tile of B to the next slot. The whole of
// [4, 4 + 2 * pairs) is packed, so these cases check the tiles the section writes. The zero flag clear of the copy, and the bank base restore the
// broadcast ends with, are covered by unpack_A_bcast_lower_copy_test.cpp.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "params.h"

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

static_assert(unpack_to_dest, "This test covers unpack to dest");
static_assert(is_fp32_dest_acc_en, "Unpack to dest of 32-bit data needs the 32-bit DEST");

// First DEST tile of the pairs: in the upper half of the 32-bit full sync section, where the broadcast leaves an offset of 256 and more
constexpr std::uint32_t FIRST_DEST_TILE = 4;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_A.h"
#include "llk_unpack_common.h"

template <ckernel::BroadcastType bcast_type>
inline void unpack_tile(const ckernel::TensorShape tensor_shape, const std::uint32_t address, const std::uint32_t src_format, const std::uint32_t dst_format)
{
    _llk_unpack_A_init_<bcast_type, false /*acc_to_dest*/, EltwiseBinaryReuseDestType::NONE, true /*unpack_to_dest*/>(
        0 /*transpose_of_faces*/, 0 /*within_face_16x16_transpose*/, tensor_shape, src_format, dst_format);
    _llk_unpack_A_<bcast_type, false /*acc_to_dest*/, EltwiseBinaryReuseDestType::NONE, true /*unpack_to_dest*/>(address, src_format, dst_format);
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces       = params.num_faces;
    const int NUM_BLOCKS                = params.NUM_BLOCKS;
    const std::uint32_t NUM_PAIRS       = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_A             = params.buffer_A;
    const Operand& buffer_B             = params.buffer_B;
#endif
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
    {
        for (std::uint32_t pair = 0; pair < NUM_PAIRS; ++pair)
        {
            const std::uint32_t tile = block * NUM_PAIRS + pair;
            unpack_tile<BROADCAST_TYPE>(tensor_shape, L1_ADDRESS(buffer_A[tile]), formats.unpack_A_src, formats.unpack_A_dst);
            unpack_tile<ckernel::BroadcastType::NONE>(tensor_shape, L1_ADDRESS(buffer_B[tile]), formats.unpack_A_src, formats.unpack_A_dst);
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_lib_math_wrappers.h"

using namespace ckernel;

template <BroadcastType bcast_type>
inline void copy_tile(const ckernel::TensorShape tensor_shape, const std::uint32_t dst_index, const std::uint32_t math_format)
{
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, bcast_type, false /*is_int_fpu_en*/, PackMode::Default>(
        tensor_shape, math_format);
    _llk_math_eltwise_unary_datacopy_wrapper_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, bcast_type, true /*unpack_to_dest*/>(
        dst_index, math_format, math_format, tensor_shape);
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces = params.num_faces;
    const int NUM_BLOCKS          = params.NUM_BLOCKS;
    const std::uint32_t NUM_PAIRS = params.NUM_TILES_IN_BLOCK;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);

    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
    {
        _llk_math_wait_for_dest_available_<dest_sync>();
        for (std::uint32_t pair = 0; pair < NUM_PAIRS; ++pair)
        {
            LLK_ASSERT(
                (FIRST_DEST_TILE + 2 * NUM_PAIRS <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                "The pairs exceed the destination register sync region");
            copy_tile<BROADCAST_TYPE>(tensor_shape, FIRST_DEST_TILE + 2 * pair, formats.math);
            copy_tile<BroadcastType::NONE>(tensor_shape, FIRST_DEST_TILE + 2 * pair + 1, formats.math);
        }
        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
    _llk_math_eltwise_unary_datacopy_uninit_<BroadcastType::NONE, true /*unpack_to_dest*/>();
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
    const std::uint32_t num_faces = params.num_faces;
    const int NUM_BLOCKS          = params.NUM_BLOCKS;
    const std::uint32_t NUM_PAIRS = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res     = params.buffer_Res;
#endif
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, 16 * 16 * 4 /*tile_size*/, FACE_R_DIM, TILE_C_DIM, num_faces);
    _llk_pack_init_wrapper_<PackMode::Default, false /*zero_output*/>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, num_faces);
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); ++block)
    {
        _llk_packer_wait_for_math_done_();
        for (std::uint32_t tile = 0; tile < 2 * NUM_PAIRS; ++tile)
        {
            _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                FIRST_DEST_TILE + tile, L1_ADDRESS(buffer_Res[(block * 2 * NUM_PAIRS) + tile]) /*address*/);
        }
        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
