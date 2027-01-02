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

// SrcB writes of the packed-format preamble (unpack) and the SrcB clears the math thread pairs with them.
constexpr std::uint32_t PACKED_SRCB_WRITES = 2;
// K tiles of the MxFp4 2x matmul preamble, shared by the unpack and math kernels.
constexpr std::uint32_t MATMUL_KT = 2;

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
    // Phase 1 is the datacopy into Dest. With a 32-bit Dest the math datacopy is an ELWADD that waits on SrcA and
    // SrcB dvalid, so the unpack must feed (and zero) SrcB as every other datacopy kernel does. Phase 2 ignores it.
    constexpr bool IS_32B_DEST_EN = is_fp32_dest_acc_en;
    // The reuse MOP picks the engine itself; llk_unpack_A_init passes UNP_A and programs the BFD that MOP reads.
    constexpr std::uint8_t bfd_phase2 =
        (REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCA) ? ckernel::trisc::BFD_ID_UNP1 : ckernel::trisc::BFD_ID_UNP0;
    const ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_num_faces(TEST_FACE_R_DIM, num_faces);

    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
        }

#ifdef REUSE_DEST_AFTER_PACKED_SRCB
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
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
                // Phase 1 datacopy consumes SrcA once per output tile, and SrcB too with a 32-bit Dest (see IS_32B_DEST_EN).
                _perf_unpack_loop_set_valid<true /*set_a*/, IS_32B_DEST_EN /*set_b*/>(OUTPUT_TILE_CNT);
                // Phase 2 reuse-dest binary consumes both sources per face.
                _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(TILE_CNT * eltwise_binary_reuse_dest_dvalids_per_tile(tensor_shape));
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                // Phase 1 and phase 2 share unpack's bank0 instruction
                // buffer, so select the phase 1 MOP before executing it.
                // Each init programs its BFD first, as llk_unpack_A_init does.
                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
                _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, TRANSPOSE_EN, IS_32B_DEST_EN>(
                    ckernel::trisc::BFD_ID_UNP0, tensor_shape, 1 /*num_tiles_per_unpack*/);
                for (std::uint32_t i = 0; i < OUTPUT_TILE_CNT; ++i)
                {
                    _llk_unpack_unary_operand_<p_unpacr::UNP_A>(i, tensor_shape);
                }

                // Select the reuse-dest phase 2 MOP after phase 1 completes.
                if constexpr (bfd_phase2 == ckernel::trisc::BFD_ID_UNP1)
                {
                    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
                }
                else
                {
                    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
                }
                _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, TRANSPOSE_EN, IS_32B_DEST_EN, REUSE_DEST_TYPE, ELTWISE_BINARY_OP>(
                    bfd_phase2, tensor_shape, 1 /*num_tiles_per_unpack*/);
                for (std::uint32_t i = 0; i < TILE_CNT; ++i)
                {
                    _llk_unpack_unary_operand_<p_unpacr::UNP_A, REUSE_DEST_TYPE>(i, tensor_shape);
                }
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
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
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

#ifdef REUSE_DEST_AFTER_PACKED_SRCB
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(PACKED_SRCB_WRITES /*iterations*/);
        }
#endif

#ifdef REUSE_DEST_AFTER_MXFP4_MATMUL
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(DataFormat::MxFp4_2x_B, DataFormat::MxFp4_2x_B);
            _llk_math_matmul_init_<MathFidelity::LoFi, false /*ENABLE_DIRECT_INDEXING*/, true /*ENABLE_2X_FORMAT*/>(
                DataFormat::MxFp4_2x_B, DataFormat::MxFp4_2x_B, 1 /*ct_dim*/, 1 /*rt_dim*/, tensor_shape, tensor_shape);
            _llk_math_wait_for_dest_available_();
            for (std::uint32_t k = 0; k < MATMUL_KT; k++)
            {
                _llk_math_matmul_block_(1 /*ct_dim*/, 1 /*rt_dim*/);
            }
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
        }
#endif

        DataFormat src_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        const int tiles_in_block  = OUTPUT_NUM_TILES_IN_BLOCK;
        const int num_tiles_accum = INPUT_NUM_TILES_IN_BLOCK / tiles_in_block;
        const int num_blocks      = INPUT_NUM_BLOCKS;

        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                // A 32-bit Dest datacopy is an ELWADD, so unpack phase 1 also feeds SrcB.
                _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en /*clear_b*/>(OUTPUT_TILE_CNT);
                _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(TILE_CNT * eltwise_binary_reuse_dest_dvalids_per_tile(tensor_shape));
            }
        }
        else
        {
            // One Dest section per pass: the kernel supports a single output block.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_();
                }
                // Datacopy and binary share math's bank0 instruction buffer.
                _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(tensor_shape);
                // Only the tiles phase 2 reuses: all input tiles would overrun a SyncHalf section.
                for (std::uint32_t i = 0; i < OUTPUT_TILE_CNT; ++i)
                {
                    _llk_math_eltwise_unary_datacopy_(i);
                }

                const DataFormat init_math_format = static_cast<DataFormat>(formats.math);
                const DataFormat dest_src_format  = ckernel::math::dest_src_format<is_fp32_dest_acc_en>(init_math_format);
                const DataFormat src_a_format     = REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCA ? dest_src_format : init_math_format;
                const DataFormat src_b_format     = REUSE_DEST_TYPE == EltwiseBinaryReuseDestType::DEST_TO_SRCB ? dest_src_format : init_math_format;
                if constexpr (is_fp32_dest_acc_en)
                {
                    // In a 32-bit Dest a Float16_b operand reaches its source register from Dest as Tf32, and the phase schedule counts its mantissa bits as
                    // such. The datacopy above ran with the data format. The Dest read format follows the SrcA format, so declare the Dest source format for
                    // both ALU sources, as the metal init (llk_math_eltwise_binary_init) and the reduce API do; the binary init below takes the per-operand
                    // formats. Float16 and Float32 are their own Dest source format.
                    _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(dest_src_format, dest_src_format);
                }
                _llk_math_eltwise_binary_init_<ELTWISE_BINARY_OP, MATH_FIDELITY, REUSE_DEST_TYPE>(src_a_format, src_b_format, tensor_shape);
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
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE packs without a math↔pack handshake.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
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
            _llk_packer_wait_for_math_done_();
            _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, 0 /*start_l1_tile_idx*/, tensor_shape);
            _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
        }
#endif
        _llk_pack_init_(bfd_pack, tensor_shape, 1 /*num_tiles_per_pack*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        const int output_tiles_in_block = OUTPUT_NUM_TILES_IN_BLOCK;
        const int output_num_blocks     = OUTPUT_NUM_BLOCKS;

        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_packer_wait_for_math_done_();
                }
                for (int block = 0; block < output_num_blocks; block++)
                {
                    for (int tile = 0; tile < output_tiles_in_block; tile++)
                    {
                        int res_tile_idx = (block * output_tiles_in_block) + tile;
                        _llk_pack_(res_tile_idx, res_tile_idx, tensor_shape);
                    }
                }
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
