// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// The column-broadcast and fused-normalisation entry points of ckernel_sfpu_binary_bcast.h on
// Quasar, driven the way the Compute API drives them: one SFPU_BINARY_CALL per tile under
// VectorMode::None, writing the result in place over the data tile.
//
// Buffer layout (params.TILE_CNT = 4 input tiles in buffer_A):
//   buffer_A[i] -> Dest[i] through Unpack-to-Dest. SFPU_BCAST_KERNEL says what each slot is:
//     COL_FULL / COL_ROWS_0_15 / COL_BAND  Dest 0 data (in place), Dest 1 column vector
//     NORMALIZE_COL / NORMALIZE_SCALAR     Dest 0 data (in place), Dest 1 mean, Dest 2 inv_std
//     NORMALIZE_COL_TWO_TILES              Dest 0, 1 data (both in place), Dest 2 mean, Dest 3 inv_std
//     RESIDUAL_NORMALIZE_COL               Dest 0 data (in place), Dest 1 residual, Dest 2 mean, Dest 3 inv_std
//   Every variant stages all four tiles, so a kernel that reads fewer leaves the rest untouched.
//   PACK reads the one Dest tile DST_TILE_IDX names, so the two-output kernel is checked one tile
//   per variant.
//
// All of these write their result over an input tile, so LOOP_FACTOR must stay 1 for a functional
// run: a second pass would see its own output.

#include <cstdint>

#include "ckernel.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

// SFPU_BCAST_KERNEL values; kept in step with SFPU_BCAST_KERNEL in helpers/test_variant_parameters.py.
constexpr std::uint32_t BCAST_KERNEL_COL_FULL                = 0;
constexpr std::uint32_t BCAST_KERNEL_COL_ROWS_0_15           = 1;
constexpr std::uint32_t BCAST_KERNEL_COL_BAND                = 2;
constexpr std::uint32_t BCAST_KERNEL_NORMALIZE_COL           = 3;
constexpr std::uint32_t BCAST_KERNEL_NORMALIZE_COL_TWO_TILES = 4;
constexpr std::uint32_t BCAST_KERNEL_RESIDUAL_NORMALIZE_COL  = 5;
constexpr std::uint32_t BCAST_KERNEL_NORMALIZE_SCALAR        = 6;

// Dest slots, as in the banner. 4 is also the 32-bit-Dest SyncHalf maximum.
constexpr std::uint32_t BCAST_TILE_CNT = 4;

#ifdef LLK_TRISC_UNPACK

#include "cfg_defines.h"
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
    LLK_ASSERT(TILE_CNT == BCAST_TILE_CNT, "every variant stages four Dest tiles");

    {
        ZONE_SCOPED("INIT")
        set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
        _llk_unpack_dest_init_();
        _llk_unpack_unary_operand_to_dest_init_(ckernel::trisc::BFD_ID_UNP0);
        PROFILER_SYNC();
    }
    {
        ZONE_SCOPED("TILE_LOOP")
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
        {
            _llk_unpack_unary_operand_to_dest_block_(0 /*l1_tile_idx*/, 0 /*dst_tile_idx*/, TILE_CNT);
            _llk_unpack_dest_dvalid_section_done_<dest_sync>();
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_sfpu/ckernel_sfpu_binary_bcast.h"
#include "llk_sfpu/llk_math_eltwise_binary_sfpu_macros.h"
#include "llk_sfpu_common.h"
#include "params.h"

using namespace ckernel;
using namespace ckernel::math;
using namespace ckernel::sfpu;

static_assert(PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "sfpu_binary_bcast test only implements L1_TO_L1");
static_assert(unpack_to_dest, "sfpu_binary_bcast test stages its operands through Unpack-to-Dest");
static_assert(SFPU_BCAST_KERNEL <= BCAST_KERNEL_NORMALIZE_SCALAR, "unknown SFPU_BCAST_KERNEL");

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const DataFormat math_format = static_cast<DataFormat>(formats.math);

    {
        ZONE_SCOPED("INIT")
        set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::SFPU>();
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        // The bcast kernels address Dest with p_sfpu::sfpmem::DEFAULT, so the SFPU resolves the Dest
        // width from ALU_ACC_CTRL_SFPU_Fp32_enabled. Without this the SFPU reads a 32-bit Dest as 16-bit.
        _llk_sfpu_hw_configure_<is_fp32_dest_acc_en>();
        _llk_math_eltwise_sfpu_init_();
        PROFILER_SYNC();
    }
    {
        ZONE_SCOPED("TILE_LOOP")
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
        {
            // Each Quasar sfpu_*_bcast_* entry point records its own replay bodies and lane mask,
            // so there is no per-kernel init to call; the shared _llk_math_eltwise_sfpu_init_()
            // above is all they need.
            if constexpr (SFPU_BCAST_KERNEL == BCAST_KERNEL_COL_FULL)
            {
                SFPU_BINARY_CALL(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_binary_bcast_full_tile_,
                    (SFPU_BINARY_OPERATION, ckernel::BroadcastType::COL),
                    0 /*dst_index_data*/,
                    1 /*dst_index_bcast*/,
                    // Written in place over the data tile.
                    0 /*dst_index_out*/,
                    VectorMode::None);
            }
            else if constexpr (SFPU_BCAST_KERNEL == BCAST_KERNEL_COL_ROWS_0_15)
            {
                SFPU_BINARY_CALL(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_binary_bcast_col_rows_0_15_,
                    (SFPU_BINARY_OPERATION),
                    0 /*dst_index_data*/,
                    1 /*dst_index_bcast*/,
                    // Written in place over the data tile.
                    0 /*dst_index_out*/,
                    VectorMode::None);
            }
            else if constexpr (SFPU_BCAST_KERNEL == BCAST_KERNEL_COL_BAND)
            {
                SFPU_BINARY_CALL(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_binary_bcast_col_band_,
                    (SFPU_BINARY_OPERATION),
                    0 /*dst_index_data*/,
                    1 /*dst_index_bcast*/,
                    // Written in place over the data tile.
                    0 /*dst_index_out*/,
                    VectorMode::None,
                    SFPU_BCAST_DATA_BAND /*data_band*/,
                    SFPU_BCAST_BCAST_BAND /*bcast_band*/);
            }
            else if constexpr (SFPU_BCAST_KERNEL == BCAST_KERNEL_NORMALIZE_COL)
            {
                SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_normalize_bcast_col_full_tile_,
                    0 /*dst_index_data*/,
                    1 /*dst_index_mean*/,
                    // Written in place over the data tile.
                    0 /*dst_index_out*/,
                    VectorMode::None,
                    2 /*dst_index_inv_std*/);
            }
            else if constexpr (SFPU_BCAST_KERNEL == BCAST_KERNEL_NORMALIZE_COL_TWO_TILES)
            {
                SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_normalize_bcast_col_two_tiles_,
                    0 /*dst_index_data*/,
                    1 /*dst_index_second_data*/,
                    // Both tiles are written in place.
                    0 /*dst_index_out*/,
                    VectorMode::None,
                    2 /*dst_index_mean*/,
                    3 /*dst_index_inv_std*/);
            }
            else if constexpr (SFPU_BCAST_KERNEL == BCAST_KERNEL_RESIDUAL_NORMALIZE_COL)
            {
                SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_residual_normalize_bcast_col_full_tile_,
                    0 /*dst_index_data*/,
                    1 /*dst_index_residual*/,
                    // Written in place over the data tile.
                    0 /*dst_index_out*/,
                    VectorMode::None,
                    2 /*dst_index_mean*/,
                    3 /*dst_index_inv_std*/);
            }
            else
            {
                SFPU_BINARY_CALL_NO_TEMPLATE_ARGS(
                    dest_sync,
                    is_fp32_dest_acc_en,
                    _calculate_sfpu_normalize_bcast_scalar_full_tile_,
                    0 /*dst_index_data*/,
                    1 /*dst_index_mean*/,
                    // Written in place over the data tile.
                    0 /*dst_index_out*/,
                    VectorMode::None,
                    2 /*dst_index_inv_std*/);
            }

            _llk_math_set_dvalid_<p_cleardvalid::SFPU, dest_sync>();
        }
        // Drain SFPU and MOP queues before PACK takes over.
        wait_sfpu_idle();
        wait_mop_idle();
        PROFILER_SYNC();
    }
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
    const std::uint32_t DST_TILE_IDX    = params.DST_TILE_IDX;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces       = params.num_faces;
    const Operand& buffer_Res           = params.buffer_Res;
#endif

    {
        ZONE_SCOPED("INIT")
        set_up_unpack_to_sfpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(ckernel::trisc::BFD_ID_PACK0, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/); // one checked tile
        PROFILER_SYNC();
    }
    {
        ZONE_SCOPED("TILE_LOOP")
        for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
        {
            _llk_pack_(DST_TILE_IDX, 0 /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
            _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_PACK
