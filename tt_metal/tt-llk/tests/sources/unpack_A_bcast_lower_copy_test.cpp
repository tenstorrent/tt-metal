// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// A broadcast (BROADCAST_TYPE: column, row or scalar) with unpack to dest in the upper half of a full sync, 32-bit DEST section (tiles 4 to 7) leaves
// the math DEST offset at 256 and more. A plain unpack to dest copy then issues the zero flag clear of its tile (ZEROACC, index local to the bank,
// bank taken from that offset) without programming the offset, so after a broadcast to DEST tile 4 + 2 * pair it clears the flags of the tile one
// bank up from its own, unless the broadcast restored the bank base. Section 1 fills DEST tiles 0 to 7 with plain copies. Section 2 runs, per pair, the
// broadcast of a tile of A to DEST tile 4 + 2 * pair and the plain copy of a tile of B to DEST tile 1 + 2 * pair. All 8 tiles of both sections are
// packed: the tiles section 2 does not write must read zero (the section end cleared DEST), the written ones must be exact.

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

// Broadcast tiles of the pairs start in the upper half of the 32-bit full sync section; the plain copy goes to the lower half
constexpr std::uint32_t BCAST_DEST_TILE = 4;
constexpr std::uint32_t COPY_DEST_TILE  = 1;
constexpr std::uint32_t FILL_TILES      = 8;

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
    const std::uint32_t NUM_PAIRS       = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_A             = params.buffer_A;
    const Operand& buffer_B             = params.buffer_B;
#endif
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst, formats.unpack_B_dst, FACE_R_DIM, FACE_R_DIM, num_faces, num_faces);
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);

    // Section 1 fills DEST tiles 0 to 7 with plain copies of A tiles 0 to 7; section 2 runs the pairs
    for (std::uint32_t t = 0; t < FILL_TILES; ++t)
    {
        unpack_tile<ckernel::BroadcastType::NONE>(tensor_shape, L1_ADDRESS(buffer_A[t]), formats.unpack_A_src, formats.unpack_A_dst);
    }
    for (std::uint32_t pair = 0; pair < NUM_PAIRS; ++pair)
    {
        unpack_tile<BROADCAST_TYPE>(tensor_shape, L1_ADDRESS(buffer_A[FILL_TILES + pair]), formats.unpack_A_src, formats.unpack_A_dst);
        unpack_tile<ckernel::BroadcastType::NONE>(tensor_shape, L1_ADDRESS(buffer_B[pair]), formats.unpack_A_src, formats.unpack_A_dst);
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
    const std::uint32_t NUM_PAIRS = params.NUM_TILES_IN_BLOCK;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces);
    _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);

    _llk_math_wait_for_dest_available_<dest_sync>();
    for (std::uint32_t t = 0; t < FILL_TILES; ++t)
    {
        copy_tile<BroadcastType::NONE>(tensor_shape, t, formats.math);
    }
    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    _llk_math_wait_for_dest_available_<dest_sync>();
    for (std::uint32_t pair = 0; pair < NUM_PAIRS; ++pair)
    {
        copy_tile<BROADCAST_TYPE>(tensor_shape, BCAST_DEST_TILE + 2 * pair, formats.math);
        copy_tile<BroadcastType::NONE>(tensor_shape, COPY_DEST_TILE + 2 * pair, formats.math);
    }
    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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
    const Operand& buffer_Res     = params.buffer_Res;
#endif
    _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(formats.pack_src, formats.pack_dst, 16 * 16 * 4 /*tile_size*/, FACE_R_DIM, TILE_C_DIM, num_faces);
    _llk_pack_init_wrapper_<PackMode::Default, false /*zero_output*/>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, num_faces);
    _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

    for (std::uint32_t block = 0; block < 2; ++block)
    {
        _llk_packer_wait_for_math_done_();
        for (std::uint32_t tile = 0; tile < FILL_TILES; ++tile)
        {
            _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, L1_ADDRESS(buffer_Res[(block * FILL_TILES) + tile]) /*address*/);
        }
        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif
