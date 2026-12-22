// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_dest_borrow.h"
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
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t INPUT_NUM_BLOCKS          = params.INPUT_NUM_BLOCKS;
    const Operand& buffer_A                       = params.buffer_A;
    const Operand& buffer_B                       = params.buffer_B;
#endif
    const std::uint32_t tiles_in_block = static_cast<std::uint32_t>(OUTPUT_NUM_TILES_IN_BLOCK);
    const std::uint32_t num_blocks     = static_cast<std::uint32_t>(INPUT_NUM_BLOCKS);

    const std::uint32_t l1_addr_16B           = (UNPACKER_ENGINE_SEL == p_unpacr::UNP_B) ? L1_ADDRESS(buffer_B[0]) : L1_ADDRESS(buffer_A[0]);
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);
    constexpr std::uint8_t bfd_unpack         = ckernel::trisc::BFD_ID_UNP0;

    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            if constexpr (unpack_to_dest)
            {
                // Isolate run types have no unpack-to-dest consumer pulse.
                set_up_zero_dest_dvalid_handshake_for_unpack();
            }
            else
            {
                set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
            }
        }

        // compute_kernel_hw_startup configures both unpackers; the 32-bit forms run transpose_init / copy_init once
        // (per DEST section when TRANSPOSE_REINIT is not NONE), the 16-bit form re-runs copy_init per DEST section.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        if constexpr (unpack_to_dest)
        {
            // The to-dest placers carry no synchronization: in L1_TO_L1 a Dest loan from math brackets them and
            // sets the section base, so every section starts at DEST tile 0.
            _llk_unpack_dest_init_();
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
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
                // Match real unpack's per-block ordering. Batching all SrcA
                // blocks before SrcB deadlocks once the test spans multiple
                // DEST blocks because math consumes SrcA then SrcB per block.
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    if constexpr (!unpack_to_dest)
                    {
                        // FP32 datacopy uses ELWADD, so SrcA and SrcB must become
                        // valid together before the separate transpose SrcB batch.
                        _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en /*set_b*/>(tiles_in_block);
                    }
                    _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(tiles_in_block);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    if constexpr (
                        unpack_to_dest && MATH_TRANSPOSE_FACES && !TRANSPOSE_BLOCK &&
                        (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE))
                    {
                        // transpose_tile: one DEST loan per tile, holding that tile's unpack and dummy SrcB valid.
                        if constexpr (TRANSPOSE_REINIT != TRANSPOSE_REINIT_NONE)
                        {
                            // transpose_init per DEST section (convert_to_hwc.cpp): its unpack half.
                            if constexpr (TRANSPOSE_REINIT == TRANSPOSE_REINIT_FORMAT_SWITCH)
                            {
                                // transpose_init of an operand in the other 32-bit format (moe_gate_common_compute.hpp: Float32, then UInt32
                                // operand in one section): only its init runs, no tile of it is transposed.
                                const std::uint32_t other_src_format = (formats.unpack_A_src == static_cast<std::uint32_t>(DataFormat::Float32))
                                                                           ? static_cast<std::uint32_t>(DataFormat::Int32)
                                                                           : static_cast<std::uint32_t>(DataFormat::Float32);
                                ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, other_src_format);
                                _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
                            }
                            if constexpr (TRANSPOSE_REINIT == TRANSPOSE_REINIT_AFTER_FOREIGN_INIT)
                            {
                                if ((loop * num_blocks + block) & 1)
                                {
                                    // Another op's unpack init: a transposing UNP_A unary, which the to-dest init below must undo.
                                    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
                                    _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, true /*transpose*/, is_fp32_dest_acc_en>(
                                        bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
                                }
                            }
                            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
                            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack);
                        }
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                            _llk_unpack_unary_operand_to_dest_tile_(block * tiles_in_block + i /*l1_tile_idx*/, i /*dst_tile_idx*/);
                            _llk_unpack_set_srcB_dummy_valid_();
                            _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                        }
                    }
                    else if constexpr (unpack_to_dest)
                    {
                        // One loan per block; the dummy SrcB valids are posted after it, in the loop below.
                        _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                        if constexpr (TRANSPOSE_BLOCK)
                        {
                            // transpose_block: one block unpack, as llk_unpack_A_block issues it.
                            _llk_unpack_unary_operand_to_dest_block_(block * tiles_in_block /*l1_tile_idx*/, 0 /*dst_tile_idx*/, tiles_in_block);
                        }
                        else
                        {
                            for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                            {
                                _llk_unpack_unary_operand_to_dest_tile_(block * tiles_in_block + i /*l1_tile_idx*/, i /*dst_tile_idx*/);
                            }
                        }
                        _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    }
                    else
                    {
                        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
                        _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(
                            bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(block * tiles_in_block + i /*l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                        }
                    }

                    if constexpr (!(unpack_to_dest && MATH_TRANSPOSE_FACES && !TRANSPOSE_BLOCK &&
                                    (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)))
                    {
                        // After datacopy consumes SrcA and clears its dvalid, provide
                        // dummy SrcA+SrcB dvalid so transpose dest can use srcA/B.
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _llk_unpack_set_srcB_dummy_valid_();
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_dest_borrow.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_transpose_dest.h"
#include "params.h"

using namespace ckernel;

static_assert(
    TRANSPOSE_REINIT <= TRANSPOSE_REINIT_FORMAT_SWITCH &&
        (TRANSPOSE_REINIT == TRANSPOSE_REINIT_NONE || (unpack_to_dest && MATH_TRANSPOSE_FACES && !TRANSPOSE_BLOCK)),
    "TRANSPOSE_REINIT models transpose_tile on 32-bit Dest");

template <bool sync_dest>
inline void run_datacopy_transpose_loop(
    const DataFormat math_format,
    const std::uint32_t loop_factor,
    const std::uint32_t num_blocks,
    const std::uint32_t tiles_in_block,
    const std::uint32_t num_faces,
    const std::uint32_t face_r_dim,
    const int dst_index)
{
    for (std::uint32_t loop = 0; loop < loop_factor; loop++)
    {
        for (std::uint32_t block = 0; block < num_blocks; block++)
        {
            if constexpr (sync_dest)
            {
                _llk_math_wait_for_dest_available_();
            }
            if constexpr (!unpack_to_dest)
            {
                // Datacopy and transpose both use bank0's instruction buffer, so each programs its MOP right before it runs.
                _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);
                _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(num_faces * face_r_dim /*num_rows_per_matrix*/, 1 /*num_matrices*/);
                for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                {
                    _llk_math_eltwise_unary_datacopy_(dst_index + i);
                }
            }
            else if constexpr (sync_dest && (!MATH_TRANSPOSE_FACES || TRANSPOSE_BLOCK))
            {
                _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                if constexpr (MATH_TRANSPOSE_FACES)
                {
                    _llk_math_transpose_dest_load_mop_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
                }
                _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
            }

            // transpose_tile (32-bit, faces on) inits once in INIT, or per section when TRANSPOSE_REINIT is not NONE;
            // topk_large_indices and copy + transpose_dest re-init per section.
            if constexpr (!(unpack_to_dest && MATH_TRANSPOSE_FACES))
            {
                // Int32/Float32 transpose dest requires non-default SrcA/SrcB format settings
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
                _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
            }
            else if constexpr (TRANSPOSE_REINIT != TRANSPOSE_REINIT_NONE)
            {
                // transpose_init per DEST section (convert_to_hwc.cpp); AFTER_FOREIGN_INIT first runs another op's init on odd sections,
                // FORMAT_SWITCH first runs transpose_init for an operand in the other 32-bit format in every section.
                if constexpr (TRANSPOSE_REINIT == TRANSPOSE_REINIT_FORMAT_SWITCH)
                {
                    const DataFormat other_format = (math_format == DataFormat::Int32) ? DataFormat::Float32 : DataFormat::Int32;
                    // transpose_init of the other operand: no datacopy init either, only transpose_dest_init.
                    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(other_format, other_format);
                    _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
                }
                if constexpr (TRANSPOSE_REINIT == TRANSPOSE_REINIT_AFTER_FOREIGN_INIT)
                {
                    if ((loop * num_blocks + block) & 1)
                    {
                        // Another op's init: a datacopy ALU config for another format pair, plus its A2D MOP and address modes,
                        // all of which transpose_init must replace.
                        const DataFormat foreign_format = (math_format == DataFormat::Float16_b) ? DataFormat::Float16 : DataFormat::Float16_b;
                        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(foreign_format, foreign_format);
                        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(
                            num_faces * face_r_dim /*num_rows_per_matrix*/, 1 /*num_matrices*/);
                    }
                }
                // No datacopy init for an operand that fits unpack-to-dest: transpose_dest_init sets the ALU config.
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
                _llk_math_transpose_dest_init_cfg_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
            }
            for (std::uint32_t i = 0; i < tiles_in_block; ++i)
            {
                if constexpr (sync_dest && unpack_to_dest && MATH_TRANSPOSE_FACES && !TRANSPOSE_BLOCK)
                {
                    // transpose_tile lends DEST to unpack for each tile and loads the MOP transpose_init left pending inside the loan.
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_math_transpose_dest_load_mop_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
                else if constexpr (!sync_dest && unpack_to_dest && MATH_TRANSPOSE_FACES)
                {
                    _llk_math_transpose_dest_load_mop_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
                }
                _llk_math_transpose_dest_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>(dst_index + i);
            }
            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            if constexpr (!sync_dest)
            {
                // Stands in for the idle pack's release, so MATH_PACK never fills up.
                ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
            }
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t INPUT_NUM_BLOCKS          = params.INPUT_NUM_BLOCKS;
    const std::uint32_t num_faces                 = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM           = params.TEST_FACE_R_DIM;
    const int DST_INDEX                           = params.DST_INDEX;
#endif
    const std::uint32_t tiles_in_block = static_cast<std::uint32_t>(OUTPUT_NUM_TILES_IN_BLOCK);
    const std::uint32_t num_blocks     = static_cast<std::uint32_t>(INPUT_NUM_BLOCKS);
    const DataFormat math_format       = static_cast<DataFormat>(formats.math);
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (
        PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE ||
        (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE && unpack_to_dest))
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Math isolate has no destination producer before FPU, so make FPU
            // the producer and restore immediate ownership of the destination.
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        if constexpr (unpack_to_dest)
        {
            if constexpr (MATH_TRANSPOSE_FACES)
            {
                // transpose_init runs no datacopy init for an operand that fits unpack-to-dest.
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
                _llk_math_transpose_dest_init_cfg_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
            }
            else
            {
                // copy_init's datacopy ALU config.
                _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);
            }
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
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                // Real unpack emits SrcA then dummy SrcB for each block.
                // Clearing all SrcA blocks first waits on data that unpack
                // cannot produce until the preceding SrcB block is consumed.
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    if constexpr (unpack_to_dest && MATH_TRANSPOSE_FACES && !TRANSPOSE_BLOCK)
                    {
                        // transpose_tile: math lends DEST for each tile's unpack, then consumes its dummy SrcB valid.
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                            _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                            _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1);
                        }
                        // The lender moves to the other DEST bank per section; pack is idle, so math takes MATH_PACK back.
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                        ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                    }
                    else
                    {
                        if constexpr (!unpack_to_dest)
                        {
                            // Match real 32-bit unpack: datacopy consumes and clears
                            // paired SrcA/SrcB before transpose consumes dummy SrcB.
                            _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en /*clear_b*/>(tiles_in_block);
                        }
                        else
                        {
                            // Stand-in lender: unpack takes each section's DEST bank through the loan, as in production.
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                            _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                        }
                        _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(tiles_in_block);
                        if constexpr (unpack_to_dest)
                        {
                            // Pack is idle, so math takes MATH_PACK back.
                            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                            ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                        }
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            run_datacopy_transpose_loop<false /*sync_dest*/>(math_format, LOOP_FACTOR, num_blocks, tiles_in_block, num_faces, TEST_FACE_R_DIM, DST_INDEX);
        }
        else
        {
            run_datacopy_transpose_loop<true /*sync_dest*/>(math_format, LOOP_FACTOR, num_blocks, tiles_in_block, num_faces, TEST_FACE_R_DIM, DST_INDEX);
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
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t OUTPUT_NUM_BLOCKS         = params.OUTPUT_NUM_BLOCKS;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const int DST_INDEX                           = params.DST_INDEX;
    const Operand& buffer_Res                     = params.buffer_Res;
#endif
    const std::uint32_t output_num_blocks     = static_cast<std::uint32_t>(OUTPUT_NUM_BLOCKS);
    const std::uint32_t output_tiles_in_block = static_cast<std::uint32_t>(OUTPUT_NUM_TILES_IN_BLOCK);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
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

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(TENSOR_SHAPE_FROM_PARAMS(params), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, output_tiles_in_block);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < output_num_blocks; block++)
                {
                    _llk_pack_(DST_INDEX, block * output_tiles_in_block /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                    // Stands in for the idle math's post, so the section done's SEMGET never underflows.
                    ckernel::trisc::t6_semaphore_post(ckernel::trisc::semaphore::MATH_PACK);
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < output_num_blocks; block++)
                {
                    _llk_packer_wait_for_math_done_();
                    _llk_pack_(DST_INDEX, block * output_tiles_in_block /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
