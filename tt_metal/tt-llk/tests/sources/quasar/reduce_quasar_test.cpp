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

// Isolate mocks: the data valids one data tile sets or clears: one on the tile-bank path (the shape rule of the LLK, and for Column more than
// one fidelity phase, as the llk_api decides), else one per face
template <bool TILE_BANK, typename FormatsT>
inline std::uint32_t tile_valids(const ckernel::TensorShape& tensor_shape, const FormatsT& formats, const bool bank_on)
{
    if constexpr (TILE_BANK)
    {
        const bool data_is_2x = static_cast<DataFormat>(formats.unpack_A_dst) == DataFormat::MxFp4_2x_A || static_cast<DataFormat>(formats.unpack_A_dst) == DataFormat::MxFp4_2x_B;
        return bank_on && ckernel::trisc::reduce_row_tile_bank_tile(tensor_shape, data_is_2x) ? 1 : tensor_shape.total_num_faces();
    }
    else
    {
        return tensor_shape.total_num_faces();
    }
}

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
    // Row or Column SUM/AVG with HiFi3/HiFi4 and 32-bit Dest takes the data tile in one source bank with one data valid, as the llk_api does;
    // REDUCE_TILE_BANK is false for a build that serves partial tiles only, which then compiles no tile-bank code
    constexpr bool tile_bank = REDUCE_TILE_BANK && (ckernel::trisc::reduce_row_tile_bank<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>() ||
                                                    ckernel::trisc::reduce_col_tile_bank<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>());
    // Column takes the tile bank only with more than one fidelity phase for the data (SrcA) and scaler (SrcB) formats, as the llk_api does
    // (reduce_col_multi_phase); both threads decide it from the same two formats
    [[maybe_unused]] const bool col_multi_phase =
        !tile_bank || REDUCE_DIM != ReduceDim::REDUCE_COL ||
        ckernel::math::math_fidelity_schedule<MATH_FIDELITY>(static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst))
                .phase_count > 1;
    // Row Max full tiles take one SrcA bank whatever tile_bank is, as the LLK inits do; a partial-tile build keeps the per-face stand-in
    [[maybe_unused]] const bool one_bank_row_max =
        REDUCE_TILE_BANK && POOL_TYPE == PoolType::MAX && REDUCE_DIM == ReduceDim::REDUCE_ROW && ckernel::trisc::reduce_row_max_tile_bank(tensor_shape_A);
    // Keep the line numbers of the base file below: the profiler zone ids hash file and line
#line 38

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
        if constexpr (tile_bank && REDUCE_DIM == ReduceDim::REDUCE_COL)
        {
            // The LLK checks the tile shape and MxFp4_2x data on both threads
            if (col_multi_phase)
            {
                _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM, tile_bank>(bfd_a, bfd_b, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, data_2x /*clear_data_src*/);
            }
            else
            {
                _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM>(bfd_a, bfd_b, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, data_2x /*clear_data_src*/);
            }
        }
        else
        {
            _llk_unpack_reduce_init_<POOL_TYPE, REDUCE_DIM, tile_bank>(bfd_a, bfd_b, tensor_shape_A, INPUT_NUM_TILES_IN_BLOCK, data_2x /*clear_data_src*/);
        }
#line 52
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
                    _perf_unpack_loop_set_valid<!data_in_srcb /*set_a*/, data_in_srcb /*set_b*/>((one_bank_row_max ? 1 : tile_valids<tile_bank>(tensor_shape_A, formats, col_multi_phase)) /*iterations*/);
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

// A skipped thread section leaves its #line unread, so each section restarts at its base line number
#line 87
#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_reduce.h"
#include "params.h"

using namespace ckernel;

// SrcA and SrcB register formats of the math thread: a build whose ids give the scaler its own format takes them from the two
// operands, as llk_math_reduce_init does (SrcA holds the scaler for Row SUM/AVG); every other build keeps the one math format
template <bool SRC_A, typename FormatsT>
inline DataFormat math_src_format(const FormatsT& formats)
{
    if constexpr (REDUCE_OPERAND_FORMATS)
    {
        return static_cast<DataFormat>((SRC_A == reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>()) ? formats.unpack_B_dst : formats.unpack_A_dst);
    }
    else
    {
        return static_cast<DataFormat>(formats.math);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const bool IS_REDUCE_TO_ONE     = params.IS_REDUCE_TO_ONE;
#endif
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    constexpr std::uint32_t max_tiles_dest    = is_fp32_dest_acc_en ? 4 : 8;
    // Reduce-to-one folds every tile into DEST index 0 inside one section, the production REDUCE_ROW shape.
    const std::uint32_t tiles_per_section = IS_REDUCE_TO_ONE ? TILE_CNT : max_tiles_dest;
    // Row or Column SUM/AVG with HiFi3/HiFi4 and 32-bit Dest takes the data tile in one source bank with one data valid, as the llk_api does;
    // REDUCE_TILE_BANK is false for a build that serves partial tiles only, which then compiles no tile-bank code
    constexpr bool tile_bank = REDUCE_TILE_BANK && (ckernel::trisc::reduce_row_tile_bank<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>() ||
                                                    ckernel::trisc::reduce_col_tile_bank<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY>());
    // Column takes the tile bank only with more than one fidelity phase for the data (SrcA) and scaler (SrcB) formats, as the llk_api does
    // (reduce_col_multi_phase); both threads decide it from the same two formats
    [[maybe_unused]] const bool col_multi_phase =
        !tile_bank || REDUCE_DIM != ReduceDim::REDUCE_COL ||
        ckernel::math::math_fidelity_schedule<MATH_FIDELITY>(static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst))
                .phase_count > 1;
    // Row Max full tiles take one SrcA bank whatever tile_bank is, as the LLK inits do; a partial-tile build keeps the per-face stand-in
    [[maybe_unused]] const bool one_bank_row_max =
        REDUCE_TILE_BANK && POOL_TYPE == PoolType::MAX && REDUCE_DIM == ReduceDim::REDUCE_ROW && ckernel::trisc::reduce_row_max_tile_bank(tensor_shape_A);
    // Keep the line numbers of the base file below: the profiler zone ids hash file and line
#line 108

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Math isolate keeps the FPU→PACK dest-dvalid producer setup.
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_src_format<true /*SRC_A*/>(formats), math_src_format<false /*SRC_A*/>(formats));

        if constexpr (tile_bank && REDUCE_DIM == ReduceDim::REDUCE_COL)
        {
            if (col_multi_phase)
            {
                _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY, DENSE_TILES, tile_bank>(
                    math_src_format<true /*SRC_A*/>(formats), math_src_format<false /*SRC_A*/>(formats), tensor_shape_A);
            }
            else
            {
                _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY, DENSE_TILES>(
                    math_src_format<true /*SRC_A*/>(formats), math_src_format<false /*SRC_A*/>(formats), tensor_shape_A);
            }
        }
        else
        {
            _llk_math_reduce_init_<POOL_TYPE, REDUCE_DIM, is_fp32_dest_acc_en, MATH_FIDELITY, DENSE_TILES, tile_bank>(
                math_src_format<true /*SRC_A*/>(formats), math_src_format<false /*SRC_A*/>(formats), tensor_shape_A);
        }
#line 126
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
                    _perf_math_loop_clear_valid<!data_in_srcb /*clear_a*/, data_in_srcb /*clear_b*/>((one_bank_row_max ? 1 : tile_valids<tile_bank>(tensor_shape_A, formats, col_multi_phase)) /*iterations*/);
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
}

#endif

#line 179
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
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const bool IS_REDUCE_TO_ONE     = params.IS_REDUCE_TO_ONE;
    const Operand& buffer_Res       = params.buffer_Res;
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

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        // Match WH/BH PACK_ISOLATE: no math↔pack handshake; pack from whatever is in dest.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_out, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape_out, 1 /*num_tiles_per_pack*/);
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
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_packer_wait_for_math_done_();
                    }
                    for (std::uint32_t block_tile = 0; block_tile < block_tiles; ++block_tile)
                    {
                        _llk_pack_(block_tile, block_start + block_tile, tensor_shape_out);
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
    uninit_zone();
}

void uninit_zone()
{
    ZONE_SCOPED("UNINIT")
    // reduce_uninit's pack half.
    _llk_pack_reduce_mask_clear_();
}
#endif
