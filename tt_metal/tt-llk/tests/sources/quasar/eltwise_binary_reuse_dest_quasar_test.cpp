// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Test for eltwise binary operations with reuse_dest on Quasar.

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

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"
#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
#include "llk_unpack_matmul.h"
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT        = params.TILE_CNT;
    const std::uint32_t OUTPUT_TILE_CNT = params.OUTPUT_TILE_CNT;
    const std::uint32_t num_faces       = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
    const Operand& buffer_A             = params.buffer_A;
    const Operand& buffer_B             = params.buffer_B;
#endif
    constexpr bool TRANSPOSE_EN             = false;
    constexpr bool IS_32B_DEST_EN           = is_fp32_dest_acc_en;
    constexpr std::uint8_t bfd_phase2       =
        (REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCA) ? ckernel::trisc::BFD_ID_UNP1 : ckernel::trisc::BFD_ID_UNP0;
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);

    {
        START_PERF_MEASURE("INIT")
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();

#ifdef REUSE_DEST_AFTER_PACKED_SRCB
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            constexpr std::uint32_t PACKED_SRCB_WRITES = 2;
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
            _llk_unpack_hw_configure_<p_unpacr::UNP_B>(DataFormat::MxFp4_2x_B);
            _llk_unpack_unary_operand_init_<p_unpacr::UNP_B, false /*TRANSPOSE_EN*/, false /*EN_32BIT_DEST*/>(
                ckernel::trisc::BFD_ID_UNP1, tensor_shape, 1 /*num_tiles_per_unpack*/);
            for (std::uint32_t k = 0; k < PACKED_SRCB_WRITES; k++)
            {
                _llk_unpack_unary_operand_<p_unpacr::UNP_B>(k, tensor_shape);
            }
        }
#endif

#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            constexpr std::uint32_t MATMUL_KT = 2;
            set_ttsync_enables<TRACK_ALL>(ckernel::TRISC_ID);
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
            _llk_unpack_hw_configure_<p_unpacr::UNP_B>(DataFormat::MxFp4_2x_B);
            _llk_unpack_hw_configure_<p_unpacr::UNP_A>(DataFormat::MxFp4_2x_B);
            _llk_unpack_matmul_init_<false /*TRANSPOSE_EN*/>(
                ckernel::trisc::BFD_ID_UNP1, ckernel::trisc::BFD_ID_UNP0, 1 /*ct_dim*/, 1 /*rt_dim*/, MATMUL_KT, tensor_shape, tensor_shape);
            for (std::uint32_t k = 0; k < MATMUL_KT; k++)
            {
                _llk_unpack_matmul_(1 /*ct_dim*/, 1 /*rt_dim*/, MATMUL_KT, k /*start_l1_tile_idx_0*/, k /*start_l1_tile_idx_1*/, tensor_shape, tensor_shape);
            }
        }
#endif

#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL_SRCA_ONLY
        _llk_unpack_hw_configure_<p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_A_dst));
#else
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst));
#endif

        // Program both BFDs and both MOP banks once in INIT: bank1 for Phase 1 datacopy, bank0 for Phase 2 reuse-dest.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        if constexpr (bfd_phase2 == ckernel::trisc::BFD_ID_UNP1)
        {
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        }
        _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, TRANSPOSE_EN, IS_32B_DEST_EN, EltwiseBinaryReuseDestType::NONE, EltwiseBinaryType::UNSET, 1u>(
            ckernel::trisc::BFD_ID_UNP0, tensor_shape, OUTPUT_TILE_CNT);
        _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, TRANSPOSE_EN, IS_32B_DEST_EN, REUSE_DEST_TYPE, ELTWISE_BINARY_OP, 0u>(
            bfd_phase2, tensor_shape, TILE_CNT);

        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            const std::uint32_t phase2_dvalids = TILE_CNT * eltwise_binary_reuse_dest_dvalids_per_tile(tensor_shape);
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _perf_unpack_loop_set_valid<true /*set_a*/, IS_32B_DEST_EN /*set_b*/>(OUTPUT_TILE_CNT);
                _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(phase2_dvalids);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _llk_unpack_unary_operand_<p_unpacr::UNP_A, EltwiseBinaryReuseDestType::NONE, 1u>(0, tensor_shape);
                _llk_unpack_unary_operand_<p_unpacr::UNP_A, REUSE_DEST_TYPE, 0u>(0, tensor_shape);
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_eltwise_binary.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"
#include "tensor_shape.h"
#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
#include "llk_math_matmul.h"
#endif

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT                  = params.TILE_CNT;
    const std::uint32_t OUTPUT_TILE_CNT           = params.OUTPUT_TILE_CNT;
    const std::uint32_t num_faces                 = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM           = params.TEST_FACE_R_DIM;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK  = params.INPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t INPUT_NUM_BLOCKS          = params.INPUT_NUM_BLOCKS;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
    const int tiles_in_block                = OUTPUT_NUM_TILES_IN_BLOCK;
    const int num_tiles_accum               = INPUT_NUM_TILES_IN_BLOCK / tiles_in_block;
    const int num_blocks                    = INPUT_NUM_BLOCKS;

    const DataFormat src_format      = static_cast<DataFormat>(formats.math);
    const DataFormat dest_src_format = ckernel::math::dest_src_format<is_fp32_dest_acc_en>(src_format);
    const DataFormat src_a_format    = REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCA ? dest_src_format : src_format;
    const DataFormat src_b_format    = REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCB ? dest_src_format : src_format;
    const bool need_phase2_reconf    = is_fp32_dest_acc_en && (dest_src_format != src_format);

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
    {
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
    }

    bool move_free_batch = false;
    {
        START_PERF_MEASURE("INIT")

#ifdef REUSE_DEST_AFTER_PACKED_SRCB
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(2);
        }
#endif

#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            constexpr std::uint32_t MATMUL_KT = 2;
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(DataFormat::MxFp4_2x_B, DataFormat::MxFp4_2x_B);
            _llk_math_matmul_init_<MathFidelity::LoFi, false /*ENABLE_DIRECT_INDEXING*/, true /*ENABLE_2X_FORMAT*/>(
                DataFormat::MxFp4_2x_B, DataFormat::MxFp4_2x_B, 1 /*ct_dim*/, 1 /*rt_dim*/, tensor_shape, tensor_shape);
            for (std::uint32_t k = 0; k < MATMUL_KT; k++)
            {
                _llk_math_matmul_block_(1 /*ct_dim*/, 1 /*rt_dim*/);
            }
            _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
        }
#endif

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
        // Phase 1 datacopy on bank1 (ADDR_MOD_4/5), batched across all OUTPUT_TILE_CNT tiles.
        _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en, 1u>(tensor_shape, OUTPUT_TILE_CNT);

        if (need_phase2_reconf)
        {
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(dest_src_format, dest_src_format);
        }
        move_free_batch = _llk_math_eltwise_binary_reuse_dest_move_free_selected_<ELTWISE_BINARY_OP, REUSE_DEST_TYPE, false /*ENABLE_DIRECT_INDEXING*/>(false);
        const std::uint32_t phase2_num_tiles = move_free_batch ? static_cast<std::uint32_t>(tiles_in_block) : 1u;
        // Phase 2 reuse-dest binary on bank0 (ADDR_MOD_0..3).
        _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE>(
            src_a_format, src_b_format, tensor_shape, false /*acc_to_dest*/, move_free_batch /*auto_inc_dest*/, phase2_num_tiles);

        if (need_phase2_reconf)
        {
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
        }

        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")

        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            const std::uint32_t phase2_dvalids = TILE_CNT * eltwise_binary_reuse_dest_dvalids_per_tile(tensor_shape);
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en /*clear_b*/>(OUTPUT_TILE_CNT);
                _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(phase2_dvalids);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if (need_phase2_reconf && loop > 0)
                {
                    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);
                }
                _llk_math_eltwise_unary_datacopy_<1u>(0);
                mop_sync();

                if (need_phase2_reconf)
                {
                    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(dest_src_format, dest_src_format);
                }
                if (move_free_batch)
                {
                    for (int block = 0; block < num_blocks; block++)
                    {
                        const std::uint32_t base_tile = static_cast<std::uint32_t>(block * tiles_in_block);
                        for (int n = 0; n < num_tiles_accum; n++)
                        {
                            _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE>(base_tile, tensor_shape);
                        }
                    }
                }
                else
                {
                    for (int block = 0; block < num_blocks; block++)
                    {
                        for (int n = 0; n < num_tiles_accum; n++)
                        {
                            for (int tile = 0; tile < tiles_in_block; tile++)
                            {
                                const int global_tile_idx = block * tiles_in_block + tile;
                                _llk_math_eltwise_binary_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE>(global_tile_idx, tensor_shape);
                            }
                        }
                    }
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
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
#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
#include "llk_pack_matmul.h"
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t OUTPUT_NUM_BLOCKS         = params.OUTPUT_NUM_BLOCKS;
    const std::uint32_t TEST_FACE_R_DIM           = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces                 = params.num_faces;
    const Operand& buffer_Res                     = params.buffer_Res;
#endif
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);
    const std::uint32_t total_output_tiles  = OUTPUT_NUM_BLOCKS * OUTPUT_NUM_TILES_IN_BLOCK;
    constexpr bool inline_pack_clr_dvalid   = (PERF_RUN_TYPE == PerfRunType::L1_TO_L1) && (dest_sync == DstSync::SyncHalf);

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
#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_pack_matmul_init_(bfd_pack, 1 /*rt_dim*/, 1 /*ct_dim*/, 1 /*num_subblocks_c_dim*/, tensor_shape);
            _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, 0 /*start_l1_tile_idx*/, tensor_shape);
            _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
#endif
        _llk_pack_init_(bfd_pack, tensor_shape, total_output_tiles, inline_pack_clr_dvalid);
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
                _llk_pack_(0, 0, tensor_shape);
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && !inline_pack_clr_dvalid)
                {
                    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
