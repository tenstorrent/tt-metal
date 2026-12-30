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

// transpose_block pipelines blocks of more than kChunk tiles in kChunk-tile chunks (mirrors transpose_block in the
// compute API); the transpose_block shape is only defined for transpose_of_faces on 32-bit unpack-to-dest.
constexpr std::uint32_t kChunk = 2;
static_assert(!TRANSPOSE_BLOCK || MATH_TRANSPOSE_FACES, "TRANSPOSE_BLOCK requires MATH_TRANSPOSE_FACES");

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

        // compute_kernel_hw_startup configures both unpackers; the 32-bit forms run transpose_init / copy_init once,
        // the 4-row 16-bit form re-runs copy_init per DEST section (8-row inits once).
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
        else if constexpr (ckernel::math::ELTWISE_MATH_ROWS == 8)
        {
            // On the 8-row arch, transpose_dest uses ADDR_MOD_2 only and no MOP/replay, so datacopy and transpose_dest
            // coexist without per-section re-init.
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
            _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(
                bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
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
                    if constexpr (!unpack_to_dest && ckernel::math::ELTWISE_MATH_ROWS == 8)
                    {
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _perf_unpack_loop_set_valid<true /*set_a*/, is_fp32_dest_acc_en /*set_b*/>(1);
                            _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(1);
                        }
                    }
                    else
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
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    if constexpr (unpack_to_dest && TRANSPOSE_BLOCK)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                            if (tiles_in_block > kChunk)
                            {
                                for (std::uint32_t c = 0; c < tiles_in_block; c += kChunk)
                                {
                                    const std::uint32_t chunk = (tiles_in_block - c < kChunk) ? (tiles_in_block - c) : kChunk;
                                    _llk_unpack_unary_operand_to_dest_block_(block * tiles_in_block + c /*l1_tile_idx*/, c /*dst_tile_idx*/, chunk);
                                    TTI_STALLWAIT(p_stall::STALL_UNPACK, 0, 0, p_stall::UNPACK0);
                                    for (std::uint32_t j = 0; j < chunk; ++j)
                                    {
                                        _llk_unpack_set_srcB_dummy_valid_();
                                    }
                                }
                                _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                            }
                            else
                            {
                                _llk_unpack_unary_operand_to_dest_block_(block * tiles_in_block /*l1_tile_idx*/, 0 /*dst_tile_idx*/, tiles_in_block);
                                _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                                for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                                {
                                    _llk_unpack_set_srcB_dummy_valid_();
                                }
                            }
                        }
                        else
                        {
                            _llk_unpack_unary_operand_to_dest_block_(block * tiles_in_block /*l1_tile_idx*/, 0 /*dst_tile_idx*/, tiles_in_block);
                            for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                            {
                                _llk_unpack_set_srcB_dummy_valid_();
                            }
                        }
                    }
                    else if constexpr (unpack_to_dest)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                        }
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _llk_unpack_unary_operand_to_dest_tile_(block * tiles_in_block + i /*l1_tile_idx*/, i /*dst_tile_idx*/);
                            // transpose_tile posts each tile's dummy SrcB valid; L1_TO_L1 hands DEST over per section,
                            // so its transposes cannot start before the section is done.
                            if constexpr (MATH_TRANSPOSE_FACES && PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
                            {
                                _llk_unpack_set_srcB_dummy_valid_();
                            }
                        }
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                        }
                    }
                    else if constexpr (ckernel::math::ELTWISE_MATH_ROWS == 8)
                    {
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(block * tiles_in_block + i /*l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                            _llk_unpack_set_srcB_dummy_valid_();
                        }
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

                    if constexpr (!((unpack_to_dest && TRANSPOSE_BLOCK) || (unpack_to_dest && MATH_TRANSPOSE_FACES && PERF_RUN_TYPE != PerfRunType::L1_TO_L1) ||
                                    (!unpack_to_dest && ckernel::math::ELTWISE_MATH_ROWS == 8)))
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

// transpose_block pipelines blocks of more than kChunk tiles in kChunk-tile chunks (mirrors transpose_block in the
// compute API); the transpose_block shape is only defined for transpose_of_faces on 32-bit unpack-to-dest.
constexpr std::uint32_t kChunk = 2;
static_assert(!TRANSPOSE_BLOCK || MATH_TRANSPOSE_FACES, "TRANSPOSE_BLOCK requires MATH_TRANSPOSE_FACES");

using namespace ckernel;

template <bool sync_dest>
inline void run_datacopy_transpose_loop(
    const DataFormat math_format,
    const std::uint32_t loop_factor,
    const std::uint32_t num_blocks,
    const std::uint32_t tiles_in_block,
    const ckernel::TensorShape& tensor_shape,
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
            if constexpr (!unpack_to_dest && transpose_dest_8row_from_risc_mode())
            {
                // On the 8-row arch, datacopy (ADDR_MOD_0/1 + bank0 MOP) and transpose_dest (ADDR_MOD_2, no MOP)
                // coexist across tiles, so interleave them per tile without re-initing.
                for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                {
                    if constexpr (is_fp32_dest_acc_en)
                    {
                        _configure_alu_cfg_<AluCfgType::DEFAULT, true>(math_format, math_format);
                    }
                    _llk_math_eltwise_unary_datacopy_(dst_index + i);
                    if constexpr (is_fp32_dest_acc_en)
                    {
                        _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, true>(math_format, math_format);
                    }
                    _llk_math_transpose_dest_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>(dst_index + i);
                }
            }
            else if constexpr (sync_dest && unpack_to_dest && TRANSPOSE_BLOCK)
            {
                _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                if (tiles_in_block > kChunk)
                {
                    for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                    {
                        _llk_math_transpose_dest_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>(dst_index + i);
                    }
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
                else
                {
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                    {
                        _llk_math_transpose_dest_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>(dst_index + i);
                    }
                }
            }
            else
            {
                if constexpr (!unpack_to_dest)
                {
                    // Datacopy and transpose both use bank0's instruction buffer on the 4-row arch, so
                    // each operation must program its MOP immediately before execution.
                    _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);
                    _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape);

                    for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                    {
                        _llk_math_eltwise_unary_datacopy_(dst_index + i);
                    }
                }
                else if constexpr (sync_dest)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }

                // transpose_tile (32-bit, faces on) inits once in INIT; topk_large_indices and 4-row copy + transpose_dest
                // re-init per section.
                if constexpr (!(unpack_to_dest && MATH_TRANSPOSE_FACES))
                {
                    // Int32/Float32 transpose dest requires non-default SrcA/SrcB format settings
                    _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
                    _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
                }
                for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                {
                    _llk_math_transpose_dest_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>(dst_index + i);
                }
            }

            if constexpr (sync_dest)
            {
                _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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
    const int DST_INDEX                           = params.DST_INDEX;
#endif
    const std::uint32_t tiles_in_block      = static_cast<std::uint32_t>(OUTPUT_NUM_TILES_IN_BLOCK);
    const std::uint32_t num_blocks          = static_cast<std::uint32_t>(INPUT_NUM_BLOCKS);
    const DataFormat math_format            = static_cast<DataFormat>(formats.math);
#ifdef MATH_TILE_SHAPE_COMPILE_TIME
    constexpr ckernel::TensorShape tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
#ifndef SPEED_OF_LIGHT
    LLK_ASSERT(tensor_shape == TENSOR_SHAPE_FROM_PARAMS(params), "the math tile shape must equal the tile shape the unpack and pack threads read");
#endif
#else
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
#endif
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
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
            // The unpack-to-dest datacopy init of transpose_init / copy_init.
            _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);
            if constexpr (MATH_TRANSPOSE_FACES)
            {
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
                _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
            }
        }
        else if constexpr (transpose_dest_8row_from_risc_mode())
        {
            _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape);
            _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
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
                    if constexpr (!unpack_to_dest && transpose_dest_8row_from_risc_mode())
                    {
                        for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                        {
                            _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en /*clear_b*/>(1);
                            _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(1);
                        }
                    }
                    else
                    {
                        if constexpr (!unpack_to_dest)
                        {
                            // Match real 32-bit unpack: datacopy consumes and clears
                            // paired SrcA/SrcB before transpose consumes dummy SrcB.
                            _perf_math_loop_clear_valid<true /*clear_a*/, is_fp32_dest_acc_en /*clear_b*/>(tiles_in_block);
                        }
                        _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(tiles_in_block);
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            run_datacopy_transpose_loop<false /*sync_dest*/>(math_format, LOOP_FACTOR, num_blocks, tiles_in_block, tensor_shape, DST_INDEX);
        }
        else
        {
            run_datacopy_transpose_loop<true /*sync_dest*/>(math_format, LOOP_FACTOR, num_blocks, tiles_in_block, tensor_shape, DST_INDEX);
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

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(TENSOR_SHAPE_FROM_PARAMS(params), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // No dest-dvalid section_done: WH/BH isolate packs without math handshake.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < output_num_blocks; block++)
                {
                    for (std::uint32_t i = 0; i < output_tiles_in_block; ++i)
                    {
                        _llk_pack_(DST_INDEX + i, block * output_tiles_in_block + i /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                    }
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
                    for (std::uint32_t i = 0; i < output_tiles_in_block; ++i)
                    {
                        _llk_pack_(DST_INDEX + i, block * output_tiles_in_block + i /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                    }
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif
