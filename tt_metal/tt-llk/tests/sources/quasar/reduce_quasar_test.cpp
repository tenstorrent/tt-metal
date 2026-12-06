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

// reduce_init runs a column SUM/AVG of MxFp4 data and scaler on MxFp4_2x_B (llk_unpack_AB_reduce_init, llk_math_reduce_init).
// Production's table format for MxFp4 is never a 2x one, so a test that picks a 2x register format keeps it.
template <PoolType pool_type, ReduceDim reduce_dim>
inline bool reduce_src_2x(const std::uint32_t data_src, const std::uint32_t scaler_src, const std::uint32_t data_dst)
{
    const bool dst_2x = data_dst == static_cast<std::uint32_t>(DataFormat::MxFp4_2x_A) || data_dst == static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B);
    return ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT && pool_type != PoolType::MAX && reduce_dim == ReduceDim::REDUCE_COL &&
           data_src == static_cast<std::uint32_t>(DataFormat::MxFp4) && scaler_src == static_cast<std::uint32_t>(DataFormat::MxFp4) && !dst_2x;
}

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
#include "llk_unpack_reduce.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"

// Out of line and after run_kernel, so adding the zone leaves run_kernel's code unchanged.
__attribute__((noipa, section(".text.uninit_zone"))) void uninit_zone();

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

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    constexpr bool data_in_srcb = reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>();
    const auto data_format      = static_cast<DataFormat>(formats.unpack_A_dst);
    const auto scaler_format    = static_cast<DataFormat>(formats.unpack_B_dst);
    const auto startup_data_format   = startup_src_format(formats.unpack_A_dst);
    const auto startup_scaler_format = startup_src_format(formats.unpack_B_dst);
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(startup_data_format, startup_scaler_format);
    {
        START_PERF_MEASURE("INIT")
        if constexpr (data_in_srcb)
        {
            // Row SUM/AVG swaps the operands: reduce_init requires reconfig_data_format(icb_scaler, icb) first.
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, is_fp32_dest_acc_en>(
                formats.unpack_B_src, static_cast<std::uint32_t>(startup_scaler_format));
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, is_fp32_dest_acc_en>(formats.unpack_A_src, static_cast<std::uint32_t>(startup_data_format));
        }
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape_A, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;

        const bool data_2x   = _is_mxfp4x2_src_fmt_(data_format);
        const bool scaler_2x = _is_mxfp4x2_src_fmt_(scaler_format);
        const bool src_2x    = reduce_src_2x<POOL_TYPE, REDUCE_DIM>(formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst);
        _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM>(bfd_a, bfd_b, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, data_2x || src_2x /*clear_data_src*/);
        // Packed MxFp4 reduce overrides the startup Float16_b on both unpackers.
        constexpr std::uint32_t data_unpacker   = data_in_srcb ? p_unpacr::UNP_B : p_unpacr::UNP_A;
        constexpr std::uint32_t scaler_unpacker = data_in_srcb ? p_unpacr::UNP_A : p_unpacr::UNP_B;
        if (data_2x)
        {
            _llk_unpack_reconfig_data_format_src_<data_unpacker, false>(formats.unpack_A_src, formats.unpack_A_dst);
        }
        if (scaler_2x)
        {
            _llk_unpack_reconfig_data_format_src_<scaler_unpacker, false>(formats.unpack_B_src, formats.unpack_B_dst);
        }
        if (src_2x)
        {
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false>(formats.unpack_A_src, static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
            _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false>(formats.unpack_B_src, static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
        }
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
    // As llk_unpack_AB_reduce_uninit: both unpackers back to the table format.
    if (reduce_src_2x<POOL_TYPE, REDUCE_DIM>(formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst))
    {
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false>(formats.unpack_A_src, formats.unpack_A_dst);
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false>(formats.unpack_A_src, formats.unpack_A_dst);
    }
    uninit_zone();
#ifdef REDUCE_THEN_DATACOPY
    // Non-reduce op right after: no unpacker format configure, so a leaked MxFp4_2x_B shows in the copy.
    _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false /*transpose*/, is_fp32_dest_acc_en>(ckernel::trisc::BFD_ID_UNP0, tensor_shape_A, 1);
    for (std::uint32_t i = 0; i < TILE_CNT; i++)
    {
        _llk_unpack_unary_operand_<p_unpacr::UNP_A>(i, tensor_shape_A);
    }
#endif
}

void uninit_zone()
{
    ZONE_SCOPED("UNINIT")
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    // From L1, so run_kernel keeps nothing live for this call.
    extern const volatile struct RuntimeParams __runtime_args_start[];
    const std::uint32_t unpack_A_src = __runtime_args_start[0].formats.unpack_A_src;
#else
    const std::uint32_t unpack_A_src = formats.unpack_A_src;
#endif
    // As llk_unpack_AB_reduce_uninit: an MxFp4 reduce puts both unpackers back to the Float16_b table format.
    if (static_cast<DataFormat>(unpack_A_src) == DataFormat::MxFp4)
    {
        _llk_unpack_reconfig_data_format_src_<ckernel::p_unpacr::UNP_A, false>(unpack_A_src, static_cast<std::uint32_t>(DataFormat::Float16_b));
        _llk_unpack_reconfig_data_format_src_<ckernel::p_unpacr::UNP_B, false>(unpack_A_src, static_cast<std::uint32_t>(DataFormat::Float16_b));
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_reduce.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

using namespace ckernel;

// Out of line and after run_kernel, so adding the zone leaves run_kernel's code unchanged.
__attribute__((noipa, section(".text.uninit_zone"))) void uninit_zone();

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

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    const auto math_format    = static_cast<DataFormat>(formats.math);
    const auto startup_format = startup_src_format(formats.math);
    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(startup_format, startup_format);
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Math isolate keeps the FPU→PACK dest-dvalid producer setup.
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        // reduce_init's ALU config, on the DEST-derived format when the reduce copies back from DEST.
        // It also overrides the startup Float16_b ALU source format of a packed MxFp4 reduce.
        const DataFormat src_format = reduce_src_2x<POOL_TYPE, REDUCE_DIM>(formats.unpack_A_src, formats.unpack_B_src, formats.unpack_A_dst) ? DataFormat::MxFp4_2x_B : math_format;
        const DataFormat alu_format =
            reduce_moves_dest_to_src<POOL_TYPE, REDUCE_DIM>() ? ckernel::math::dest_src_format<is_fp32_dest_acc_en>(src_format) : src_format;
        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(alu_format, alu_format);
        _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>(src_format, src_format, tensor_shape_A);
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
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_();
                    }
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        const std::uint32_t dst_tile_idx = IS_REDUCE_TO_ONE ? 0 : block_tile;
                        _llk_math_reduce_<POOL_TYPE, REDUCE_DIM>(dst_tile_idx, tensor_shape_A);
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
                    {
                        // Stands in for the idle pack's release, so MATH_PACK never fills up.
                        ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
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
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_math_wait_for_dest_available_();
        }
        for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
        {
            _llk_math_reduce_<POOL_TYPE, REDUCE_DIM>(block_tile, tensor_shape_A);
        }
        // Same Dest hand-over as the pass above: the semaphore scheme in L1_TO_L1.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
        else
        {
            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        }
    }
#endif
    uninit_zone();
#ifdef REDUCE_THEN_DATACOPY
    {
        const DataFormat copy_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(copy_format, copy_format);
        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(copy_format, copy_format);
        _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(tensor_shape_A.total_num_faces() * tensor_shape_A.face_r_dim, 1);
        for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
        {
            if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
            {
                _llk_math_wait_for_dest_available_();
            }
            _llk_math_eltwise_unary_datacopy_(0);
            // Same Dest hand-over as the reduce above: the semaphore scheme in L1_TO_L1.
            if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
            {
                _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
            else
            {
                _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
            }
        }
    }
#endif
}

void uninit_zone()
{
    ZONE_SCOPED("UNINIT")
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

// Out of line and after run_kernel, so adding the zone leaves run_kernel's code unchanged.
__attribute__((noipa, section(".text.uninit_zone"))) void uninit_zone();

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

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_A, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
    _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
    _llk_pack_init_(bfd_pack, tensor_shape_A, 1 /*num_tiles_per_pack*/);
    {
        START_PERF_MEASURE("INIT")
        // Match WH/BH PACK_ISOLATE: no math↔pack handshake; pack from whatever is in dest.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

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
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_packer_wait_for_math_done_();
                    }
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        _llk_pack_(block_tile, block_start + block_tile, tensor_shape_A);
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
                    {
                        // Stands in for the idle math's post, so the section done's SEMGET never underflows.
                        ckernel::trisc::t6_semaphore_post(ckernel::trisc::semaphore::MATH_PACK);
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
                    {
                        _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
#ifdef REDUCE_MXFP4_2X_AFTER_WHOLE
    _llk_pack_reduce_mask_config_<REDUCE_DIM>(tensor_shape_A);
    for (std::uint32_t block_start = 0; block_start < output_tile_cnt; block_start += max_tiles_dest)
    {
        const std::uint32_t block_tiles = std::min(output_tile_cnt - block_start, max_tiles_dest);
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_packer_wait_for_math_done_();
        }
        for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
        {
            _llk_pack_(block_tile, block_start + block_tile, tensor_shape_A);
        }
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
        }
        else
        {
            _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
    _llk_pack_reduce_mask_clear_();
#endif
    uninit_zone();
#ifdef REDUCE_THEN_DATACOPY
    for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
    {
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_packer_wait_for_math_done_();
        }
        _llk_pack_(0, tile, tensor_shape_A);
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
        }
        else
        {
            _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
    }
#endif
}

void uninit_zone()
{
    ZONE_SCOPED("UNINIT")
    // reduce_uninit's pack half.
    _llk_pack_reduce_mask_clear_();
}
#endif
