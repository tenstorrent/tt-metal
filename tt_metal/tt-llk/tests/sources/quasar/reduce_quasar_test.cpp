// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"
#include "tensor_shape.h"

using namespace ckernel;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
#include "llk_unpack_reduce.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT                 = params.TILE_CNT;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK = params.INPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                      = params.buffer_A;
    const Operand& buffer_B                      = params.buffer_B;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    const bool data_is_2x                     = (static_cast<DataFormat>(formats.unpack_A_dst) == DataFormat::MxFp4_2x_A || static_cast<DataFormat>(formats.unpack_A_dst) == DataFormat::MxFp4_2x_B);
    const bool single_bank_data               = (tensor_shape_A.total_num_faces() == NUM_FACES && tensor_shape_A.face_r_dim == MAX_FACE_R_DIM && (!data_is_2x || (REDUCE_DIM == ReduceDim::REDUCE_COL && POOL_TYPE != PoolType::MAX)));
    {
        START_PERF_MEASURE("INIT")
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape_A, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;

        constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
        const auto data_format      = static_cast<DataFormat>(formats.unpack_A_dst);
        const auto scaler_format    = static_cast<DataFormat>(formats.unpack_B_dst);
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(data_in_srcb ? scaler_format : data_format, data_in_srcb ? data_format : scaler_format);
        const bool data_2x = (data_format == DataFormat::MxFp4_2x_A || data_format == DataFormat::MxFp4_2x_B);
        _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM>(bfd_a, bfd_b, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, data_2x /*clear_data_src*/, true /*init_clear_src*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            if (single_bank_data)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(TILE_CNT);
                }
            }
            else
            {
                const std::uint32_t nf = tensor_shape_A.total_num_faces();
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
                    {
                        constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
                        _perf_unpack_loop_set_valid<data_in_srcb /*set_a*/, !data_in_srcb /*set_b*/>(1 /*iterations*/);
                        _perf_unpack_loop_set_valid<!data_in_srcb /*set_a*/, data_in_srcb /*set_b*/>(nf);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t i = 0; i < TILE_CNT; i += INPUT_NUM_TILES_IN_BLOCK)
                {
                    _llk_unpack_reduce_<POOL_TYPE, REDUCE_DIM>(i, 0 /*start_l1_tile_idx_1*/, tensor_shape_A);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_reduce.h"
#include "params.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT = params.TILE_CNT;
    const bool IS_REDUCE_TO_ONE  = params.IS_REDUCE_TO_ONE;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    const bool data_is_2x                     = (static_cast<DataFormat>(formats.unpack_A_dst) == DataFormat::MxFp4_2x_A || static_cast<DataFormat>(formats.unpack_A_dst) == DataFormat::MxFp4_2x_B);
    const bool single_bank_data               = (tensor_shape_A.total_num_faces() == NUM_FACES && tensor_shape_A.face_r_dim == MAX_FACE_R_DIM && (!data_is_2x || (REDUCE_DIM == ReduceDim::REDUCE_COL && POOL_TYPE != PoolType::MAX)));
    constexpr std::uint32_t max_tiles_dest    = is_fp32_dest_acc_en ? 4 : 8;
    const std::uint32_t tiles_per_section     = IS_REDUCE_TO_ONE ? TILE_CNT : max_tiles_dest;
    const std::uint32_t output_tile_cnt  = IS_REDUCE_TO_ONE ? 1 : TILE_CNT;
    const std::uint32_t pack_block_tiles = std::min(output_tile_cnt, max_tiles_dest);
    // For SyncHalf full-block sections, PACK clears dest-dvalid inline on the final PACR0_TILE_INC
    // (avoiding the ~50-cycle pack pipeline drain of STALLWAIT(PACK)), and MATH gates its per-bank
    // ZEROACC behind a 1-cycle dest-dvalid-checked FPU probe + STALLWAIT(STALL_MATH, MATH).
    const bool inline_pack_clr_dvalid = (dest_sync == DstSync::SyncHalf) && (output_tile_cnt % pack_block_tiles == 0);
    const bool auto_inc_dest = !IS_REDUCE_TO_ONE;

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
    {
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            TTI_ZEROACC(p_zeroacc::CLR_ALL, is_fp32_dest_acc_en, 0, ADDR_MOD_0, 0);
        }
    }
    {
        START_PERF_MEASURE("INIT")
        constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
        const auto data_fmt         = static_cast<DataFormat>(formats.unpack_A_dst);
        const auto scaler_fmt       = static_cast<DataFormat>(formats.unpack_B_dst);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math));
        _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY, DENSE_TILES>(
            data_in_srcb ? scaler_fmt : data_fmt, data_in_srcb ? data_fmt : scaler_fmt, tensor_shape_A, auto_inc_dest);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            if (single_bank_data)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(TILE_CNT);
                }
            }
            else
            {
                const std::uint32_t nf = tensor_shape_A.total_num_faces();
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
                    {
                        constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
                        _perf_math_loop_clear_valid<!data_in_srcb /*clear_a*/, data_in_srcb /*clear_b*/>(nf);
                        _perf_math_loop_clear_valid<data_in_srcb /*clear_a*/, !data_in_srcb /*clear_b*/>(1 /*iterations*/);
                    }
                }
            }
        }
        else
        {
            std::uint32_t math_section_idx = 0u;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += tiles_per_section)
                {
                    const std::uint32_t block_tiles = std::min(TILE_CNT - block_start, tiles_per_section);
                    TTI_SETRWC(0, 0, 0, p_setrwc::SET_D);
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        if (inline_pack_clr_dvalid && math_section_idx >= 2u)
                        {
                            if constexpr (REDUCE_DIM == ReduceDim::REDUCE_ROW && POOL_TYPE != PoolType::MAX)
                            {
                                TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_7, 0);
                            }
                            else
                            {
                                tti_pool_instr_func<POOL_TYPE, p_gpool::CLR_NONE, p_gpool::DIM_16X16, ADDR_MOD_7, p_gpool::INDEX_DIS, 0>();
                            }
                            TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::NOTHING, p_stall::NOTHING, p_stall::MATH);
                            TT_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_7, math_section_idx & 1u);
                        }
                    }
                    ++math_section_idx;
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        _llk_math_reduce_<POOL_TYPE, REDUCE_DIM, true /*SKIP_DST_ADDR*/>(0, tensor_shape_A);
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

__attribute__((noipa, section(".text.uninit_zone"))) void uninit_zone();

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT = params.TILE_CNT;
    const bool IS_REDUCE_TO_ONE  = params.IS_REDUCE_TO_ONE;
    const Operand& buffer_Res    = params.buffer_Res;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    const ckernel::TensorShape tensor_shape_dense =
        REDUCE_DIM == ckernel::ReduceDim::REDUCE_COL
            ? (tensor_shape_A.num_faces_c_dim == 2 ? ckernel::TensorShape {1, FACE_C_DIM, 1, 2} : ckernel::TensorShape {FACE_R_DIM, FACE_C_DIM, 1, 1})
        : REDUCE_DIM == ckernel::ReduceDim::REDUCE_ROW ? ckernel::TensorShape {FACE_R_DIM, FACE_C_DIM, tensor_shape_A.num_faces_r_dim, 1}
                                                       : ckernel::TensorShape {FACE_R_DIM, FACE_C_DIM, 1, 1};
    const ckernel::TensorShape tensor_shape_out = DENSE_TILES ? tensor_shape_dense : tensor_shape_A;
    constexpr std::uint32_t max_tiles_dest      = is_fp32_dest_acc_en ? 4 : 8;
    const std::uint32_t output_tile_cnt         = IS_REDUCE_TO_ONE ? 1 : TILE_CNT;
    const std::uint32_t pack_block_tiles        = std::min(output_tile_cnt, max_tiles_dest);
    const bool multi_tile_pack        = (output_tile_cnt % pack_block_tiles == 0);
    const bool inline_pack_clr_dvalid = (PERF_RUN_TYPE == PerfRunType::L1_TO_L1) && (dest_sync == DstSync::SyncHalf) && multi_tile_pack;

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_out, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape_out, multi_tile_pack ? pack_block_tiles : 1u, inline_pack_clr_dvalid);
        _llk_pack_reduce_mask_config_<REDUCE_DIM>(tensor_shape_out);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_start = 0; block_start < output_tile_cnt; block_start += max_tiles_dest)
                {
                    const std::uint32_t block_tiles = std::min(output_tile_cnt - block_start, max_tiles_dest);
                    if (multi_tile_pack)
                    {
                        _llk_pack_(0, block_start, tensor_shape_out);
                    }
                    else
                    {
                        for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                        {
                            _llk_pack_(block_tile, block_start + block_tile, tensor_shape_out);
                        }
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        if (!inline_pack_clr_dvalid)
                        {
                            _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    uninit_zone();
}

void uninit_zone()
{
    ZONE_SCOPED("UNINIT")
    _llk_pack_reduce_mask_clear_();
}
#endif
