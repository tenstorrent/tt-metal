// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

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

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_binary_operands.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT                  = params.TILE_CNT;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK  = params.INPUT_NUM_TILES_IN_BLOCK;
    [[maybe_unused]] const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                       = params.buffer_A;
    const Operand& buffer_B                       = params.buffer_B;
#endif
#if defined(RUN_TWICE) || defined(REINIT_LOFI_BETWEEN_RUNS)
    const std::uint32_t num_tiles_per_call = ACC_TO_DEST ? 1 : INPUT_NUM_TILES_IN_BLOCK / OUTPUT_NUM_TILES_IN_BLOCK;
#else
    const std::uint32_t num_tiles_per_call = INPUT_NUM_TILES_IN_BLOCK;
#endif

    {
        START_PERF_MEASURE("INIT")
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst));
        _llk_unpack_binary_operands_init_(bfd_a, bfd_b, tensor_shape, num_tiles_per_call);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(LOOP_FACTOR * TILE_CNT);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t i = 0; i < TILE_CNT; i += num_tiles_per_call)
                {
                    _llk_unpack_binary_operands_(i, i, tensor_shape);
#if defined(RUN_TWICE) || defined(REINIT_LOFI_BETWEEN_RUNS)
                    _llk_unpack_binary_operands_(i, i, tensor_shape);
#endif
#ifdef REINIT_LOFI_BETWEEN_RUNS
                    _llk_unpack_binary_operands_(i, i, tensor_shape);
#endif
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#ifdef FORMAT_INT32
const bool is_int_fpu_en = true;
#else
const bool is_int_fpu_en = false;
#endif

#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"
#include "params.h"
#include "tensor_shape.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT                  = params.TILE_CNT;
    const std::uint32_t NUM_BLOCKS                = params.NUM_BLOCKS;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK  = params.INPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
#endif
    const bool inline_pack_clr_dvalid =
        (PERF_RUN_TYPE == PerfRunType::L1_TO_L1) && (dest_sync == DstSync::SyncHalf);
    const std::uint32_t num_tiles_per_accum = INPUT_NUM_TILES_IN_BLOCK / OUTPUT_NUM_TILES_IN_BLOCK;
    const DataFormat math_format            = static_cast<DataFormat>(formats.math);
    const auto fidelity                     = math_fidelity_schedule<MATH_FIDELITY>(math_format, math_format);
    const bool high_fidelity                = (ELTWISE_BINARY_OP == EltwiseBinaryType::ELWMUL) && (fidelity.phase_count > 1);
    const std::uint32_t tile_groups         = padded_tile_rows(tensor_shape) >> rows_log2(ELTWISE_MATH_ROWS);
    [[maybe_unused]] const bool plain_phase_major            = !ENABLE_DIRECT_INDEXING && high_fidelity && (tile_groups == 2 || tile_groups == 4 || tile_groups == 8);
#if defined(RUN_TWICE) || defined(REINIT_LOFI_BETWEEN_RUNS)
    const bool auto_inc_dest                = false;
    const std::uint32_t math_tiles_per_call = 1u;
#else
    const bool batch_no_acc                 = !ACC_TO_DEST && (!high_fidelity || plain_phase_major);
    const bool batch_acc_lofi               = ACC_TO_DEST && !high_fidelity;
    const bool auto_inc_dest                = !ACC_TO_DEST || batch_acc_lofi;
    const std::uint32_t math_tiles_per_call = batch_no_acc ? OUTPUT_NUM_TILES_IN_BLOCK : (batch_acc_lofi ? num_tiles_per_accum : 1u);
#endif

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
    {
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && ACC_TO_DEST)
        {
            if (!inline_pack_clr_dvalid)
            {
                TTI_ZEROACC(p_zeroacc::CLR_ALL, is_fp32_dest_acc_en, 0, ADDR_MOD_0, 0);
            }
        }
    }
    {
        START_PERF_MEASURE("INIT")

#ifdef REINIT_DECOY_FORMAT
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(REINIT_DECOY_FORMAT, REINIT_DECOY_FORMAT);
        _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING>(
            REINIT_DECOY_FORMAT, REINIT_DECOY_FORMAT, tensor_shape, ACC_TO_DEST, auto_inc_dest);
#endif
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING>(
            math_format, math_format, tensor_shape, ACC_TO_DEST, auto_inc_dest, math_tiles_per_call);

        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(LOOP_FACTOR * TILE_CNT);
        }
        else
        {
            [[maybe_unused]] const std::uint32_t tile_row_stride = padded_tile_rows(tensor_shape);
            [[maybe_unused]] std::uint32_t math_clear_bank_id    = 0u;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; block++)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && ACC_TO_DEST)
                    {
                        if (inline_pack_clr_dvalid)
                        {
                            if (math_clear_bank_id == 0u)
                            {
                                TTI_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_0, 0);
                            }
                            else
                            {
                                TTI_ZEROACC(p_zeroacc::CLR_HALF, is_fp32_dest_acc_en, 0, ADDR_MOD_0, 1);
                            }
                            math_clear_bank_id ^= 1u;
                        }
                    }
                    if (auto_inc_dest)
                    {
                        TTI_SETRWC(0, 0, 0, p_setrwc::SET_D);
                        const std::uint32_t num_calls = INPUT_NUM_TILES_IN_BLOCK / math_tiles_per_call;
                        for (std::uint32_t call = 0; call < num_calls; ++call)
                        {
                            _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING, true /*SKIP_DST_ADDR*/>(
                                0, tensor_shape);
                        }
                    }
                    else
                    {
                        for (std::uint32_t dest_idx = 0; dest_idx < OUTPUT_NUM_TILES_IN_BLOCK; ++dest_idx)
                        {
                            TT_SETRWC(0, 0, dest_idx * tile_row_stride, p_setrwc::SET_D);
                            for (std::uint32_t tile = 0; tile < num_tiles_per_accum; ++tile)
                            {
                                _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING, true /*SKIP_DST_ADDR*/>(
                                    dest_idx, tensor_shape);
#ifdef REINIT_LOFI_BETWEEN_RUNS
                                _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, MathFidelity::LoFi, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING>(
                                    math_format, math_format, tensor_shape, ACC_TO_DEST, false);
                                TT_SETRWC(0, 0, dest_idx * tile_row_stride, p_setrwc::SET_D);
                                _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MathFidelity::LoFi, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING, true /*SKIP_DST_ADDR*/>(
                                    dest_idx, tensor_shape);
                                _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING>(
                                    math_format, math_format, tensor_shape, ACC_TO_DEST, false);
                                TT_SETRWC(0, 0, dest_idx * tile_row_stride, p_setrwc::SET_D);
                                _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING, true /*SKIP_DST_ADDR*/>(
                                    dest_idx, tensor_shape);
#endif
#ifdef RUN_TWICE
                                _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE, ENABLE_DIRECT_INDEXING, true /*SKIP_DST_ADDR*/>(
                                    dest_idx, tensor_shape);
#endif
                            }
                        }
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

void run_kernel(RUNTIME_PARAMETERS params)
{
    const auto tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_BLOCKS                = params.NUM_BLOCKS;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res                     = params.buffer_Res;
#endif
    const bool inline_pack_clr_dvalid =
        (PERF_RUN_TYPE == PerfRunType::L1_TO_L1) && (dest_sync == DstSync::SyncHalf);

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

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape, OUTPUT_NUM_TILES_IN_BLOCK, inline_pack_clr_dvalid);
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
                for (std::uint32_t block = 0; block < NUM_BLOCKS; block++)
                {
                    _llk_pack_(0, block * OUTPUT_NUM_TILES_IN_BLOCK, tensor_shape);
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
}

#endif
