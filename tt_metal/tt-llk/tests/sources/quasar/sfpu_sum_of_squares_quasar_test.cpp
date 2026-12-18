// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

using namespace ckernel;
#include "params.h" // SUM_OF_SQUARES_*, is_fp32_dest_acc_en

// Sum of squares along the rows of Dest tiles (ckernel_sfpu_sum_of_squares.h). All tiles are one Dest section.
//  - stream  : every tile is folded (the last one over its first rows only) and the sums, scaled by 1 / N, are
//              stored as row 0 of tile 0.
//  - exchange: Dest tile t is unit t's tile of squares; each unit stores the raw column sums of its tile in
//              slot 0 of that tile, and the combine leaves rsqrt(sum / N + eps) as row 0 of tile 0.

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand_to_dest.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_A             = params.buffer_A;
#endif

    set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);

    _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
    _llk_unpack_dest_init_();
    _llk_unpack_unary_operand_to_dest_init_(ckernel::trisc::BFD_ID_UNP0);
    _llk_unpack_unary_operand_to_dest_block_(0 /*l1_tile_idx*/, 0 /*dst_tile_idx*/, TILE_CNT);
    _llk_unpack_dest_dvalid_section_done_<dest_sync>();
}

#endif

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_sfpu/ckernel_sfpu_rsqrt.h"
#include "llk_sfpu/ckernel_sfpu_sum_of_squares.h"
#include "llk_sfpu/llk_math_eltwise_unary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT  = params.TILE_CNT;
    const std::uint32_t DST_INDEX = params.DST_INDEX;
#endif

    set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();

    const DataFormat math_format = static_cast<DataFormat>(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

    _llk_math_eltwise_sfpu_init_();

    if constexpr (SUM_OF_SQUARES_EXCHANGE)
    {
        // Each unit: the column sums of its tile, stored raw in slot 0 of that tile.
        for (std::uint32_t unit = 0; unit < SUM_OF_SQUARES_UNITS; ++unit)
        {
            sum_of_squares_clear();
            SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(dest_sync, is_fp32_dest_acc_en, sum_of_squares_add_tile, DST_INDEX + unit, VectorMode::RC_custom);
            SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, sum_of_squares_store_slot, (1 /* N */), DST_INDEX + unit, VectorMode::RC_custom, 0u /* slot */);
        }

        // The accurate path reads the constants rsqrt_init programs; the approximate one needs none.
        rsqrt_init<!SUM_OF_SQUARES_ACCURATE_RSQRT /* APPROXIMATION_MODE */>();

        SFPU_UNARY_CALL(
            dest_sync,
            is_fp32_dest_acc_en,
            sum_of_squares_exchange_combine_to_row,
            (SUM_OF_SQUARES_UNITS, SUM_OF_SQUARES_SAMPLES, SUM_OF_SQUARES_ACCURATE_RSQRT),
            DST_INDEX,
            VectorMode::RC_custom,
            SUM_OF_SQUARES_EPS_BITS);
    }
    else
    {
        // One stream over every tile; the last tile contributes its first SUM_OF_SQUARES_LAST_ROWS rows.
        sum_of_squares_clear();
        for (std::uint32_t tile = 0; tile < TILE_CNT; ++tile)
        {
            if (tile == TILE_CNT - 1 && SUM_OF_SQUARES_LAST_ROWS != TILE_R_DIM)
            {
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(
                    dest_sync, is_fp32_dest_acc_en, sum_of_squares_update_rows, DST_INDEX + tile, VectorMode::RC_custom, SUM_OF_SQUARES_LAST_ROWS);
            }
            else
            {
                SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(dest_sync, is_fp32_dest_acc_en, sum_of_squares_update_tile, DST_INDEX + tile, VectorMode::RC_custom);
            }
        }
        SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, sum_of_squares_store_row, (SUM_OF_SQUARES_SAMPLES), DST_INDEX, VectorMode::RC_custom);
    }

    _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();

    wait_sfpu_idle();
    wait_fpu_idle();
    wait_mop_idle();
}

#endif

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
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
#endif

    set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);

    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE, TILE_CNT);
    _llk_pack_(DST_INDEX, 0 /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
}
#endif
