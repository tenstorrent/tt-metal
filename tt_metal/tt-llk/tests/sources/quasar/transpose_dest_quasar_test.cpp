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
            if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && unpack_to_dest && dest_sync == DstSync::SyncHalf && ckernel::math::ELTWISE_MATH_ROWS == 8)
            {
                const std::uint32_t total_tiles = num_blocks * tiles_in_block;
                LLK_ASSERT(LOOP_FACTOR == 1 || (total_tiles % 4u) == 0u, "4-slot ring across LOOP_FACTOR > 1 requires total_tiles divisible by 4");
                const std::uint32_t ring_chunk  = (total_tiles >= 4u && (total_tiles & 3u) == 0u) ? 4u : tiles_in_block;
                const std::uint32_t ring_blocks = total_tiles / ring_chunk;
                TT_SEMINIT((ring_chunk == 4u) ? 3u : ring_chunk, 0, 0, semaphore::t6_sem(semaphore::PACK_UNPACK));
                TT_SEMINIT(ring_chunk, 0, 0, semaphore::t6_sem(semaphore::MATH_UNPACK));
                _llk_unpack_set_srcB_dummy_valid_();
                {
                    ckernel::ckernel_template u_mop(
                        ring_chunk,
                        1,
                        TT_OP_SEMPOST(0, semaphore::t6_sem(semaphore::PACK_UNPACK)),
                        TT_OP_UNPACR_DEST_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, ckernel::trisc::BFD_ID_UNP0, 0 /*SetDatValid*/));
                    u_mop.set_start_op(TT_OP_SEMWAIT(
                        p_stall::STALL_UNPACK | p_stall::STALL_SYNC | p_stall::STALL_TDMA,
                        p_stall::STALL_ON_MAX,
                        0,
                        semaphore::t6_sem(semaphore::PACK_UNPACK)));
                    u_mop.set_end_ops(
                        TT_OP_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::UNPACK0),
                        TT_OP_SEMPOST(0, semaphore::t6_sem(semaphore::MATH_UNPACK)));
                    u_mop.program_bank0_sw_cntl(instrn_buffer);
                }
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    TTI_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
                    for (std::uint32_t block = 0; block < ring_blocks; ++block)
                    {
                        TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_unpacr::UNP_A, 0);
                        ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
                    }
                }
            }
            else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && !unpack_to_dest && !is_fp32_dest_acc_en && ckernel::math::ELTWISE_MATH_ROWS == 8 && dest_sync == DstSync::SyncHalf)
            {
                _llk_unpack_set_srcB_dummy_valid_();
                _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, false /*32b*/>(
                    bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, tiles_in_block);
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t block = 0; block < num_blocks; block++)
                    {
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(block * tiles_in_block, ckernel::DEFAULT_TENSOR_SHAPE);
                    }
                }
            }
            else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && !unpack_to_dest && is_fp32_dest_acc_en && ckernel::math::ELTWISE_MATH_ROWS == 8 && dest_sync == DstSync::SyncHalf)
            {
                const std::uint32_t total_tiles = num_blocks * tiles_in_block;
                const std::uint32_t batch       = (total_tiles >= 4u && (total_tiles & 3u) == 0u) ? 4u : tiles_in_block;
                const std::uint32_t micro       = (batch == 4u) ? 2u : batch;
                _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, false /*32b*/>(
                    bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, micro);
                constexpr std::uint32_t SRC_UNP = (UNPACKER_ENGINE_SEL == p_unpacr::UNP_B) ? p_unpacr::UNP_B : p_unpacr::UNP_A;
                const std::uint32_t retag_srcb  = retag_insn_for_cleared_srcb(bfd_unpack);
                const std::uint32_t clr_srcb    = nop_insn_for_unused_unpacker_engine<SRC_UNP>();
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t t = 0; t < total_tiles; t += micro)
                    {
                        if constexpr (UNPACKER_ENGINE_SEL == p_unpacr::UNP_A)
                        {
                            TT_INSN(retag_srcb);
                        }
                        TT_INSN(clr_srcb);
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(t, ckernel::DEFAULT_TENSOR_SHAPE);
                        _llk_unpack_set_srcB_dummy_valid_();
                    }
                }
            }
            else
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
    if constexpr (sync_dest && unpack_to_dest && dest_sync == DstSync::SyncHalf && transpose_dest_8row_from_risc_mode())
    {
        if constexpr (!MATH_TRANSPOSE_FACES)
        {
            _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
            _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
        }
        ckernel::trisc::_set_dest_section_base_<TRISC_ID>(0);
        addr_mod_t {.dest = {.incr = 64}}.set(ADDR_MOD_1);
        ckernel::load_replay_buf<0, 32>(
            []
            {
                if constexpr (MATH_TRANSPOSE_FACES)
                {
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 48);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 48);
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 16);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 32);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 16);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 32, ADDR_MOD_1);
                }
                else
                {
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 16);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 16);
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 32);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 48);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 32);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 48, ADDR_MOD_1);
                }
            });
        const std::uint32_t total_tiles = num_blocks * tiles_in_block;
        const std::uint32_t ring_chunk  = (dst_index == 0u && total_tiles >= 4u && (total_tiles & 3u) == 0u) ? 4u : tiles_in_block;
        const std::uint32_t ring_blocks = total_tiles / ring_chunk;
        {
            ckernel::ckernel_template m_mop(
                ring_chunk,
                1,
                TT_OP_SEMGET(0, semaphore::t6_sem(semaphore::MATH_UNPACK)),
                TT_OP_REPLAY(0, 32, 0, 0, 0, 0));
            m_mop.set_start_op(TT_OP_SEMWAIT(
                p_stall::STALL_MATH | p_stall::STALL_SYNC,
                p_stall::STALL_ON_ZERO,
                0,
                semaphore::t6_sem(semaphore::MATH_UNPACK)));
            m_mop.set_end_ops(
                TT_OP_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::MATH),
                TT_OP_SEMPOST(0, semaphore::t6_sem(semaphore::MATH_PACK)));
            m_mop.program_bank0_sw_cntl(instrn_buffer);
        }
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
        for (std::uint32_t loop = 0; loop < loop_factor; loop++)
        {
            for (std::uint32_t block = 0; block < ring_blocks; ++block)
            {
                TT_SETRWC(p_setrwc::CLR_NONE, 0, (dst_index << 6), p_setrwc::SET_D);
                ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
            }
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, p_setrwc::SET_D);
        TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
        return;
    }
    if constexpr (sync_dest && !unpack_to_dest && !is_fp32_dest_acc_en && transpose_dest_8row_from_risc_mode() && dest_sync == DstSync::SyncHalf)
    {
        ckernel::trisc::_set_dest_section_base_<TRISC_ID>(0);
        addr_mod_t {.dest = {.incr = 64}}.set(ADDR_MOD_1);
        ckernel::load_replay_buf<0, 25>(
            []
            {
                _llk_math_transpose_dest_emit_16b_reads_<MATH_TRANSPOSE_FACES>();
                TTI_MOVA2D(0, 0, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 64);
                TTI_MOVA2D(0, 8, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 72);
                TTI_MOVA2D(0, 16, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 80);
                TTI_MOVA2D(0, 24, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 88);
                _llk_math_transpose_dest_emit_16b_writes_<MATH_TRANSPOSE_FACES>();
                TTI_MOVA2D(0, 32, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 96);
                TTI_MOVA2D(0, 40, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 104);
                TTI_MOVA2D(0, 48, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 112);
                TTI_MOVA2D(0, 56, ADDR_MOD_1, ckernel::math::FPU_MOV_ROWS, 120);
                TTI_CLEARDVALID(p_cleardvalid::CLR_SRCA_VLD, 0, 0, 0, 0, 0);
            });
        if (tiles_in_block > 1)
        {
            ckernel::ckernel_template p_mop(tiles_in_block - 1, 1, TT_OP_REPLAY(0, 25, 0, 0, 0, 0));
            p_mop.program_bank0_sw_cntl(instrn_buffer);
        }
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH, p_stall::WAIT_SFPU, p_stall::SRCB_VLD);
        for (std::uint32_t loop = 0; loop < loop_factor; loop++)
        {
            for (std::uint32_t block = 0; block < num_blocks; block++)
            {
                const std::uint32_t bank_base = ckernel::trisc::_get_dest_buffer_base_();
                TT_SETRWC(p_setrwc::CLR_NONE, 0, (dst_index << 6) + bank_base, p_setrwc::SET_D);
                TTI_MOVA2D(0, 0, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 0);
                TTI_MOVA2D(0, 8, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 8);
                TTI_MOVA2D(0, 16, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 16);
                TTI_MOVA2D(0, 24, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 24);
                TTI_MOVA2D(0, 32, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 32);
                TTI_MOVA2D(0, 40, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 40);
                TTI_MOVA2D(0, 48, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 48);
                TTI_MOVA2D(0, 56, ADDR_MOD_2, ckernel::math::FPU_MOV_ROWS, 56);
                TTI_CLEARDVALID(p_cleardvalid::CLR_SRCA_VLD, 0, 0, 0, 0, 0);
                if (tiles_in_block > 1)
                {
                    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
                }
                _llk_math_transpose_dest_emit_16b_reads_<MATH_TRANSPOSE_FACES>();
                _llk_math_transpose_dest_emit_16b_writes_<MATH_TRANSPOSE_FACES>();
                _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
            }
        }
        TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, p_setrwc::SET_D);
        TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
        return;
    }
    if constexpr (sync_dest && !unpack_to_dest && is_fp32_dest_acc_en && transpose_dest_8row_from_risc_mode() && dest_sync == DstSync::SyncHalf)
    {
        const std::uint32_t total_tiles = num_blocks * tiles_in_block;
        const std::uint32_t batch = (dst_index == 0u && total_tiles >= 4u && (total_tiles & 3u) == 0u) ? 4u : tiles_in_block;
        const std::uint32_t micro = (batch == 4u) ? 2u : batch;
        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, true /*32b*/, true /*HOLD_ZERO_SRC*/>(tensor_shape, micro);
        ckernel::trisc::_set_dest_section_base_<TRISC_ID>(0);
        addr_mod_t {.dest = {.incr = 64}}.set(ADDR_MOD_4);
        ckernel::load_replay_buf<0, 32>(
            []
            {
                if constexpr (MATH_TRANSPOSE_FACES)
                {
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 48);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 48);
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 16);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 32);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 16);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 32, ADDR_MOD_4);
                }
                else
                {
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 16);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 0);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 16);
                    _llk_math_transpose_dest_emit_face_read_<true>(0, 32);
                    _llk_math_transpose_dest_emit_face_read_<true>(32, 48);
                    _llk_math_transpose_dest_emit_face_write_<true>(0, 32);
                    _llk_math_transpose_dest_emit_face_write_<true>(32, 48, ADDR_MOD_4);
                }
            });
        for (std::uint32_t loop = 0; loop < loop_factor; loop++)
        {
            for (std::uint32_t t = 0; t < total_tiles; t += batch)
            {
                const std::uint32_t bank_base = ckernel::trisc::_get_dest_buffer_base_();
                for (std::uint32_t sub = 0; sub < batch; sub += micro)
                {
                    _llk_math_eltwise_unary_datacopy_<true /*USE_SETRWC*/>(dst_index + sub);
                    TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
                    TTI_STALLWAIT(p_stall::STALL_MATH, 0, 0, p_stall::SRCB_VLD);
                    TT_SETRWC(p_setrwc::CLR_NONE, 0, ((dst_index + sub) << 6) + bank_base, p_setrwc::SET_D);
                    for (std::uint32_t i = 0; i < micro; ++i)
                    {
                        TTI_REPLAY(0, 32, 0, 0, 0, 0);
                    }
                    TTI_CLEARDVALID(p_cleardvalid::CLR_SRCB_VLD, 0, 0, 0, 0, 0);
                }
                TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, p_setrwc::SET_D);
                _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
            }
        }
        return;
    }
    for (std::uint32_t loop = 0; loop < loop_factor; loop++)
    {
        for (std::uint32_t block = 0; block < num_blocks; block++)
        {
            if constexpr (sync_dest && !(!unpack_to_dest && dest_sync == DstSync::SyncHalf))
            {
                _llk_math_wait_for_dest_available_();
            }
            if constexpr (!unpack_to_dest && transpose_dest_8row_from_risc_mode())
            {
                // On the 8-row arch, datacopy (ADDR_MOD_0/1/3 + bank0 MOP) and transpose_dest (ADDR_MOD_2, no MOP)
                // coexist across tiles, and both share MOV_OPS_EXPLICIT_FORMAT on Float16_b 32-bit Dest.
                for (std::uint32_t i = 0; i < tiles_in_block; ++i)
                {
                    _llk_math_eltwise_unary_datacopy_(dst_index + i);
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
                if constexpr (!unpack_to_dest && dest_sync == DstSync::SyncHalf)
                {
                    _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
                }
                else
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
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
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        if constexpr (unpack_to_dest && dest_sync == DstSync::SyncHalf && ckernel::math::ELTWISE_MATH_ROWS == 8)
        {
            _reset_dest_register_offset_();
            _set_dest_section_base_<TRISC_ID>(0);
            set_up_zero_dest_dvalid_handshake_for_math();
            TTI_SEMINIT(4, 0, 0, semaphore::t6_sem(semaphore::MATH_PACK));
        }
        else if constexpr (!unpack_to_dest && dest_sync == DstSync::SyncHalf)
        {
            _reset_dest_register_offset_();
            _set_dest_section_base_<TRISC_ID>(0);
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }
        else
        {
            _llk_math_pack_sync_init_<dest_sync>();
        }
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
            if constexpr (MATH_TRANSPOSE_FACES || (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && dest_sync == DstSync::SyncHalf && transpose_dest_8row_from_risc_mode()))
            {
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, is_fp32_dest_acc_en>(math_format, math_format);
                _llk_math_transpose_dest_init_<MATH_TRANSPOSE_FACES, is_fp32_dest_acc_en>();
            }
        }
        else if constexpr (transpose_dest_8row_from_risc_mode())
        {
            if constexpr (is_fp32_dest_acc_en)
            {
                // Float16_b in SrcA/SrcB is an exact subset of Tf32, so ELWADD datacopy and transpose_dest
                // share MOV_OPS_EXPLICIT_FORMAT with no per-tile ALU reconfiguration.
                LLK_ASSERT(math_format == DataFormat::Float16_b, "shared MOV_OPS_EXPLICIT_FORMAT branch requires Float16_b");
                _configure_alu_cfg_<AluCfgType::MOV_OPS_EXPLICIT_FORMAT, true>(math_format, math_format);
            }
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
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE || (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && unpack_to_dest && dest_sync == DstSync::SyncHalf))
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(TENSOR_SHAPE_FROM_PARAMS(params), L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        constexpr bool ring_pack     = (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && unpack_to_dest && dest_sync == DstSync::SyncHalf && ckernel::math::ELTWISE_MATH_ROWS == 8);
        constexpr bool dvalid_pack   = (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 && !unpack_to_dest && dest_sync == DstSync::SyncHalf);
        if constexpr (dvalid_pack)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }
        const std::uint32_t pack_total_tiles = output_num_blocks * output_tiles_in_block;
        const std::uint32_t pack_batch = (dvalid_pack && is_fp32_dest_acc_en && DST_INDEX == 0 && pack_total_tiles >= 4u && (pack_total_tiles & 3u) == 0u) ? 4u : output_tiles_in_block;
        const std::uint32_t pack_chunk = ring_pack ? 1u : pack_batch;
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, pack_chunk, dvalid_pack);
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
                    _llk_pack_(DST_INDEX, block * output_tiles_in_block /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
                }
            }
        }
        else if constexpr (unpack_to_dest && dest_sync == DstSync::SyncHalf && ckernel::math::ELTWISE_MATH_ROWS == 8)
        {
            const std::uint32_t total_tiles = output_num_blocks * output_tiles_in_block;
            const std::uint32_t ring_chunk  = (DST_INDEX == 0 && total_tiles >= 4u && (total_tiles & 3u) == 0u) ? 4u : output_tiles_in_block;
            const std::uint32_t ring_blocks = total_tiles / ring_chunk;
            {
                ckernel::ckernel_template p_mop(
                    ring_chunk,
                    1,
                    TT_OP_SEMGET(0, semaphore::t6_sem(semaphore::MATH_PACK)),
                    TT_OP_PACR0_TILE_INC(1 /*Dst_Tile_Idx_Inc*/, 1 /*Src_Tile_Idx_Inc*/, ckernel::trisc::BFD_ID_PACK0, 0 /*ClrDatValid*/));
                p_mop.set_start_op(TT_OP_SEMWAIT(
                    p_stall::STALL_TDMA | p_stall::STALL_SYNC,
                    p_stall::STALL_ON_ZERO,
                    0,
                    semaphore::t6_sem(semaphore::MATH_PACK)));
                p_mop.set_end_ops(
                    TT_OP_STALLWAIT(p_stall::STALL_SYNC, 0, 0, p_stall::PACK),
                    TT_OP_SEMGET(0, semaphore::t6_sem(semaphore::PACK_UNPACK)));
                p_mop.program_bank0_sw_cntl(instrn_buffer);
            }
            if (total_tiles > 0) { _llk_sync_spin_until_posted_(semaphore::MATH_PACK); }
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                TTI_SET_DST_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, 0);
                for (std::uint32_t block = 0; block < ring_blocks; ++block)
                {
                    TT_SET_SRC_TILE_FACE_ROW_IDX(p_set_inc_sel::TILE_SEL, p_pacr::PACK0, DST_INDEX);
                    ckernel::ckernel_template::run_bank0_sw_cntl(instrn_buffer);
                }
            }
        }
        else if constexpr (!unpack_to_dest && dest_sync == DstSync::SyncHalf)
        {
            const std::uint32_t pack_total_tiles = output_num_blocks * output_tiles_in_block;
            const std::uint32_t pack_batch = (is_fp32_dest_acc_en && DST_INDEX == 0 && pack_total_tiles >= 4u && (pack_total_tiles & 3u) == 0u) ? 4u : output_tiles_in_block;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t t = 0; t < pack_total_tiles; t += pack_batch)
                {
                    _llk_pack_(DST_INDEX, t /*start_l1_tile_idx*/, ckernel::DEFAULT_TENSOR_SHAPE);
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
