// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// Each Dest section takes three input tiles of the swept tile shape, buffer_A[3 * block + i] -> Dest[i], runs one SFPU
// chain on them and packs all three back, buffer_Res[3 * block + i] = Dest[i]. SFPU_DEST_CHAIN selects the chain:
//   * SFPU_DEST_CHAIN_NEGATE_ADD:     negate Dest[0] and Dest[1] in place, then add them into Dest[DST_TILE_IDX]
//   * SFPU_DEST_CHAIN_WHERE:          where(Dest[0], Dest[1], Dest[2]) into Dest[DST_TILE_IDX], through the replayed
//                                     face walk
//   * SFPU_DEST_CHAIN_TILE32X32_ONLY: negate the 32x32 Dest slot DST_TILE_IDX with a kernel that takes
//                                     trisc::Tile32x32Only
//
// The SFPU calls name no tile shape, as the Compute API's do, so every Dest index has to land on the tile the copy
// put there and the vector mode has to stay inside it: Python checks the tiles the chain must leave alone too. The
// tagged kernel is the exception: its index and its faces are those of a 32x32 tile whatever shape the copy recorded,
// so it covers the 64 Dest rows from 64 * DST_TILE_IDX on. Two ways of filling Dest, selected by `unpack_to_dest`:
//   * unpack_to_dest=false: UNPACK -> SrcA -> FPU datacopy -> Dest
//   * unpack_to_dest=true:  UNPACK writes Dest directly

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

constexpr std::uint32_t TILES_PER_BLOCK = 3;
// The third tile of a section: the false operand of where, and the tile the negate and add chain must not reach.
constexpr std::uint32_t SFPU_DEST_GUARD_TILE_IDX = 2;

// Values of SFPU_DEST_CHAIN.
constexpr std::uint32_t SFPU_DEST_CHAIN_NEGATE_ADD     = 0;
constexpr std::uint32_t SFPU_DEST_CHAIN_WHERE          = 1;
constexpr std::uint32_t SFPU_DEST_CHAIN_TILE32X32_ONLY = 2;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_BLOCKS = params.NUM_BLOCKS;
    const Operand& buffer_A        = params.buffer_A;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);

    if constexpr (unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::UNPACK, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }
    else
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

    if constexpr (is_fp32_dest_acc_en && !unpack_to_dest)
    {
        // The 32-bit Dest datacopy is an ELWADD, which reads the SrcB format too.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
    }
    else
    {
        _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
    }

    if constexpr (unpack_to_dest)
    {
        _llk_unpack_dest_init_();
        _llk_unpack_unary_operand_to_dest_init_(bfd_unpack, tensor_shape);
    }
    else
    {
        _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tensor_shape, 1 /*num_tiles*/);
    }

    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); block++)
    {
        const std::uint32_t l1_tile_idx = block * TILES_PER_BLOCK;
        if constexpr (unpack_to_dest)
        {
            _llk_unpack_unary_operand_to_dest_block_(l1_tile_idx, 0 /*dst_tile_idx*/, TILES_PER_BLOCK, 1 /*l1_tile_stride*/, tensor_shape);
            _llk_unpack_dest_dvalid_section_done_<dest_sync>();
        }
        else
        {
            for (std::uint32_t tile = 0; tile < TILES_PER_BLOCK; tile++)
            {
                _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(l1_tile_idx + tile /*l1_tile_idx*/, tensor_shape);
            }
        }
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "ckernel_sfpu_binary.h"
#include "ckernel_sfpu_negative.h"
#include "ckernel_sfpu_where.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_math_eltwise_ternary_sfpu_macros.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

namespace ckernel::sfpu
{
// Negates the face at the Dest counter. A kernel for 32x32 tiles only: the tag makes the SFPU call size its Dest index
// and walk its faces as a 32x32 tile.
inline void negate_face_of_32x32_tile(trisc::Tile32x32Only = {})
{
    _calculate_negative_<false /*APPROXIMATION_MODE*/, SFPU_ITERATIONS>();
}
} // namespace ckernel::sfpu

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_BLOCKS       = params.NUM_BLOCKS;
    // The chain on the tagged kernel names the result index alone.
    [[maybe_unused]] const std::uint32_t SRC0_TILE_IDX = params.SRC0_TILE_IDX;
    [[maybe_unused]] const std::uint32_t SRC1_TILE_IDX = params.SRC1_TILE_IDX;
    const std::uint32_t DST_TILE_IDX     = params.DST_TILE_IDX;
    const std::uint32_t SFPU_VECTOR_MODE = params.SFPU_VECTOR_MODE;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    const VectorMode vector_mode            = static_cast<VectorMode>(SFPU_VECTOR_MODE);

    if constexpr (unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::SFPU>({dest_dvalid_client::UNPACK, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }
    else
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::FPU>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
        set_up_dest_dvalid_per_thread<dest_dvalid_client::SFPU>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }

    const DataFormat math_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

    // Either init records the Dest stride of the tile shape; the SFPU calls below read it.
    if constexpr (unpack_to_dest)
    {
        _llk_math_eltwise_unary_datacopy_unpack_to_dest_init_(tensor_shape);
    }
    else
    {
        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(
            tensor_shape.total_num_faces() * tensor_shape.face_r_dim /*num_rows_per_matrix*/, 1 /*num_matrices*/);
    }
    if constexpr (SFPU_DEST_CHAIN == SFPU_DEST_CHAIN_WHERE)
    {
        _llk_math_eltwise_ternary_sfpu_init_<SfpuType::where>();
    }
    else
    {
        _llk_math_eltwise_sfpu_init_();
    }

    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); block++)
    {
        if constexpr (!unpack_to_dest)
        {
            for (std::uint32_t tile = 0; tile < TILES_PER_BLOCK; tile++)
            {
                _llk_math_eltwise_unary_datacopy_(tile);
            }
            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        }

        if constexpr (SFPU_DEST_CHAIN == SFPU_DEST_CHAIN_WHERE)
        {
            // The sfpmem mode of Float32 is DEFAULT, which loads and stores the float tiles of either Dest width.
            SFPU_TERNARY_CALL(
                dest_sync,
                is_fp32_dest_acc_en,
                calculate_where,
                (DataFormat::Float32, false /*APPROXIMATION_MODE*/),
                SRC0_TILE_IDX,
                SRC1_TILE_IDX,
                SFPU_DEST_GUARD_TILE_IDX,
                DST_TILE_IDX,
                vector_mode);
        }
        else if constexpr (SFPU_DEST_CHAIN == SFPU_DEST_CHAIN_TILE32X32_ONLY)
        {
            // The slot is 64 Dest rows at row 64 * DST_TILE_IDX, whatever tile shape the copy recorded.
            SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(dest_sync, is_fp32_dest_acc_en, negate_face_of_32x32_tile, DST_TILE_IDX, vector_mode);
        }
        else
        {
            // Negating tile 0 must leave tile 1 alone, and negating tile 1 must find it and leave tile 2 alone.
            SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, _calculate_negative_, (false /*APPROXIMATION_MODE*/, SFPU_ITERATIONS), SRC0_TILE_IDX, vector_mode);
            SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, _calculate_negative_, (false /*APPROXIMATION_MODE*/, SFPU_ITERATIONS), SRC1_TILE_IDX, vector_mode);
            SFPU_BINARY_CALL(
                dest_sync,
                is_fp32_dest_acc_en,
                calculate_sfpu_binary,
                (false /*APPROXIMATION_MODE*/, BinaryOp::ADD, SFPU_ITERATIONS, is_fp32_dest_acc_en),
                SRC0_TILE_IDX,
                SRC1_TILE_IDX,
                DST_TILE_IDX,
                vector_mode);
        }
        _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
    }

    wait_sfpu_idle();
    wait_fpu_idle();
    wait_mop_idle();
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_BLOCKS = params.NUM_BLOCKS;
    const Operand& buffer_Res      = params.buffer_Res;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);

    if constexpr (unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::PACK>({dest_dvalid_client::UNPACK, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }
    else
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::PACK>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_init_(bfd_pack, tensor_shape, 1 /*num_tiles*/);

    for (std::uint32_t block = 0; block < static_cast<std::uint32_t>(NUM_BLOCKS); block++)
    {
        for (std::uint32_t tile = 0; tile < TILES_PER_BLOCK; tile++)
        {
            _llk_pack_(tile, block * TILES_PER_BLOCK + tile /*start_l1_tile_idx*/, tensor_shape);
        }
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}

#endif // LLK_TRISC_PACK
