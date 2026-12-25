// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// SFPU square on TRISC3 (isolated). MATH does datacopy SRC->DEST when !unpack_to_dest.
// Same structure and coverage as sfpu_square_quasar_test but SFPU runs on TRISC3.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "quasar_test_common.h"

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
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_A             = params.buffer_A;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
#endif

    if constexpr (unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::UNPACK, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }
    else
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
    constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

    if constexpr (is_fp32_dest_acc_en && !unpack_to_dest)
    {
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
    }
    else
    {
        _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
    }

    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);
    if constexpr (unpack_to_dest)
    {
        _llk_unpack_dest_init_();
        _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
    }
    else
    {
        _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(
            bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, section_tiles);
    }

    for (std::uint32_t section = 0; section < num_sections; ++section)
    {
        if constexpr (unpack_to_dest)
        {
            _llk_unpack_unary_operand_to_dest_block_(section * section_tiles /*l1_tile_idx*/, 0 /*dst_tile_idx*/, section_tiles);
            _llk_unpack_dest_dvalid_section_done_<dest_sync>();
        }
        else
        {
            _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(section * section_tiles /*l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        }
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces       = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
    if constexpr (!unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::FPU>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});

        DataFormat src_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape);

        const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
        const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);
        for (std::uint32_t section = 0; section < num_sections; ++section)
        {
            for (std::uint32_t i = 0; i < section_tiles; ++i)
            {
                _llk_math_eltwise_unary_datacopy_(DST_INDEX + i);
            }
            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        }

        wait_fpu_idle();
        wait_mop_idle();
    }
}

#endif

#ifdef LLK_TRISC_ISOLATE_SFPU

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_sfpu/ckernel_sfpu_square.h"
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

    if constexpr (unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::SFPU>({dest_dvalid_client::UNPACK, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});

        const DataFormat math_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
    }
    else
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::SFPU>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }

    _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();

    _llk_math_eltwise_sfpu_init_();
    init_square();

    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);
    for (std::uint32_t section = 0; section < num_sections; ++section)
    {
        for (std::uint32_t i = 0; i < section_tiles; ++i)
        {
            SFPU_UNARY_CALL(dest_sync, is_fp32_dest_acc_en, calculate_square, (SFPU_ITERATIONS), DST_INDEX + i, VectorMode::RC);
        }
        _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
    }

    wait_sfpu_idle();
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
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t DST_INDEX       = params.DST_INDEX;
#endif

    if constexpr (unpack_to_dest)
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::PACK>({dest_dvalid_client::UNPACK, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }
    else
    {
        set_up_dest_dvalid_per_thread<dest_dvalid_client::PACK>({dest_dvalid_client::FPU, dest_dvalid_client::SFPU, dest_dvalid_client::PACK});
    }

    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
        ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    const std::uint32_t section_tiles = tiles_per_dest_section<dest_sync, is_fp32_dest_acc_en>(TILE_CNT);
    const std::uint32_t num_sections  = dest_section_count(TILE_CNT, section_tiles);
    _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, section_tiles);
    for (std::uint32_t section = 0; section < num_sections; ++section)
    {
        _llk_pack_(DST_INDEX, section * section_tiles /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}
#endif
