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
    const std::uint32_t LOOP_FACTOR              = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT                 = params.TILE_CNT;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK = params.INPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                      = params.buffer_A;
    const Operand& buffer_B                      = params.buffer_B;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

    {
        START_PERF_MEASURE("INIT")
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape_A, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;

        constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
        const auto data_format      = static_cast<DataFormat>(formats.unpack_A_dst);
        const auto scaler_format    = static_cast<DataFormat>(formats.unpack_B_dst);
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(data_in_srcb ? scaler_format : data_format, data_in_srcb ? data_format : scaler_format);
        const bool data_2x = data_format == DataFormat::MxFp4_2x_A || data_format == DataFormat::MxFp4_2x_B;
        _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM>(bfd_a, bfd_b, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, data_2x /*clear_data_src*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
                {
                    constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
                    _perf_unpack_loop_set_valid<data_in_srcb /*set_a*/, !data_in_srcb /*set_b*/>(1 /*iterations*/);
                    _perf_unpack_loop_set_valid<!data_in_srcb /*set_a*/, data_in_srcb /*set_b*/>(tensor_shape_A.total_num_faces());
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
#ifdef REDUCE_MXFP4_2X_AFTER_WHOLE
    // The pass above left SrcB written whole; reduce again on MxFp4_2x_B, set up as llk_unpack_AB_reduce_init does.
    _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM>(
        ckernel::trisc::BFD_ID_UNP0, ckernel::trisc::BFD_ID_UNP1, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, true /*clear_data_src*/);
    _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false /*EN_32BIT_DEST*/>(formats.unpack_A_src, static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
    _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false /*EN_32BIT_DEST*/>(formats.unpack_B_src, static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
    for (std::uint32_t i = 0; i < TILE_CNT; i += INPUT_NUM_TILES_IN_BLOCK)
    {
        _llk_unpack_reduce_<POOL_TYPE, REDUCE_DIM>(i, 0 /*start_l1_tile_idx_1*/, tensor_shape_A);
    }
#endif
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
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const bool IS_REDUCE_TO_ONE     = params.IS_REDUCE_TO_ONE;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    constexpr std::uint32_t max_tiles_dest    = is_fp32_dest_acc_en ? 4 : 8;
    // Reduce-to-one folds every tile into DEST index 0 inside one section, the production REDUCE_ROW shape.
    const std::uint32_t tiles_per_section = IS_REDUCE_TO_ONE ? TILE_CNT : max_tiles_dest;

    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE measures pack alone (WH/BH style): skip FPU→PACK dest-dvalid.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math));

        // reduce_init's ALU config, on the DEST-derived format when the reduce copies back from DEST.
        const DataFormat alu_format = reduce_moves_dest_to_src<POOL_TYPE, REDUCE_DIM>()
                                          ? ckernel::math::dest_src_format<is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.math))
                                          : static_cast<DataFormat>(formats.math);
        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(alu_format, alu_format);
        _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>(
            static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math), tensor_shape_A);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
                {
                    constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
                    _perf_math_loop_clear_valid<!data_in_srcb /*clear_a*/, data_in_srcb /*clear_b*/>(tensor_shape_A.total_num_faces());
                    _perf_math_loop_clear_valid<data_in_srcb /*clear_a*/, !data_in_srcb /*clear_b*/>(1 /*iterations*/);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += tiles_per_section)
                {
                    const std::uint32_t block_tiles = std::min(TILE_CNT - block_start, tiles_per_section);
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        const std::uint32_t dst_tile_idx = IS_REDUCE_TO_ONE ? 0 : block_tile;
                        _llk_math_reduce_<POOL_TYPE, REDUCE_DIM>(dst_tile_idx, tensor_shape_A);
                    }
                    if constexpr (PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE)
                    {
                        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
#ifdef REDUCE_MXFP4_2X_AFTER_WHOLE
    // As llk_math_reduce_init for MxFp4 data and scaler.
    _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(DataFormat::MxFp4_2x_B, DataFormat::MxFp4_2x_B);
    _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>(DataFormat::MxFp4_2x_B, DataFormat::MxFp4_2x_B, tensor_shape_A);
    for (std::uint32_t block_start = 0; block_start < TILE_CNT; block_start += tiles_per_section)
    {
        const std::uint32_t block_tiles = std::min(TILE_CNT - block_start, tiles_per_section);
        for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
        {
            _llk_math_reduce_<POOL_TYPE, REDUCE_DIM>(block_tile, tensor_shape_A);
        }
        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
    }
#endif
}

#endif

#ifdef LLK_TRISC_PACK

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
    const std::uint32_t LOOP_FACTOR = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const bool IS_REDUCE_TO_ONE     = params.IS_REDUCE_TO_ONE;
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    constexpr std::uint32_t max_tiles_dest    = is_fp32_dest_acc_en ? 4 : 8;
    const std::uint32_t output_tile_cnt       = IS_REDUCE_TO_ONE ? 1 : TILE_CNT;

    {
        START_PERF_MEASURE("INIT")
        // Match WH/BH PACK_ISOLATE: no math↔pack handshake; pack from whatever is in dest.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_A, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape_A, 1 /*num_tiles_per_pack*/);
        _llk_pack_reduce_mask_config_<REDUCE_DIM>(tensor_shape_A);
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
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        _llk_pack_(block_tile, block_start + block_tile, tensor_shape_A);
                    }
                    if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
                    {
                        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        _llk_pack_reduce_mask_clear_();
        PROFILER_SYNC();
    }
#ifdef REDUCE_MXFP4_2X_AFTER_WHOLE
    _llk_pack_reduce_mask_config_<REDUCE_DIM>(tensor_shape_A);
    for (std::uint32_t block_start = 0; block_start < output_tile_cnt; block_start += max_tiles_dest)
    {
        const std::uint32_t block_tiles = std::min(output_tile_cnt - block_start, max_tiles_dest);
        for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
        {
            _llk_pack_(block_tile, block_start + block_tile, tensor_shape_A);
        }
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
    _llk_pack_reduce_mask_clear_();
#endif
}
#endif
