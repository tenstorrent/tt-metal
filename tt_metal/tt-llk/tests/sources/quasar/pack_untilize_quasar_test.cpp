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

// Separate block so include sorting keeps it after the headers build.h depends on.
#include "params.h"
#include "ckernel_trisc_common.h"
#include "tensor_shape.h"

// A row wider than one Dest section is untilized in FULL_CT_DIM / BLOCK_CT_DIM column blocks, one Dest section each,
// as the pack_untilize compute API does.
static_assert(FULL_CT_DIM % BLOCK_CT_DIM == 0, "FULL_CT_DIM must be divisible by BLOCK_CT_DIM");
// The LLK only checks the largest section (full 16-bit Dest), so bound the block by this sync mode and Dest width.
static_assert(
    BLOCK_CT_DIM <= ckernel::trisc::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>(),
    "Block must fit in one Dest section");
constexpr std::uint32_t NUM_COL_BLOCKS = FULL_CT_DIM / BLOCK_CT_DIM;
// NARROW_ROW packs FACE_C_DIM datums per tile in each output row, the first face column.
constexpr std::uint32_t ROW_NUM_DATUMS = NARROW_ROW ? ckernel::FACE_C_DIM : ckernel::TILE_C_DIM;

template <ckernel::DstSync DEST_SYNC, bool EN_32BIT_DEST, std::uint32_t BLOCK_RT, std::uint32_t BLOCK_CT, std::uint32_t FULL_CT = BLOCK_CT>
constexpr std::uint32_t pack_untilize_section_rows(const ckernel::TensorShape& tensor_shape)
{
    if constexpr (FULL_CT != BLOCK_CT)
    {
        return 1;
    }
    constexpr std::uint32_t bank_rows =
        (DEST_SYNC == ckernel::DstSync::SyncHalf ? ckernel::trisc::DEST_REGISTER_HALF_SIZE : ckernel::trisc::DEST_REGISTER_FULL_SIZE) >>
        (EN_32BIT_DEST ? 1 : 0);
    const std::uint32_t tile_rows  = ckernel::padded_tile_rows(tensor_shape);
    const std::uint32_t bank_tiles = bank_rows / tile_rows;
    const std::uint32_t max_tiles  = (bank_tiles < ckernel::MOP_LOOP_LEN_MAX) ? bank_tiles : ckernel::MOP_LOOP_LEN_MAX;
    std::uint32_t max_rows         = max_tiles / BLOCK_CT;
    if (max_rows > BLOCK_RT)
    {
        max_rows = BLOCK_RT;
    }
    if (max_rows == 0)
    {
        max_rows = 1;
    }
    for (std::uint32_t rows = max_rows; rows > 1; rows--)
    {
        if (BLOCK_RT % rows == 0)
        {
            return rows;
        }
    }
    return 1;
}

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
    const std::uint32_t TILE_CNT    = params.TILE_CNT;
    const Operand& buffer_A         = params.buffer_A;
    const Operand& buffer_B         = params.buffer_B;
#endif
    constexpr std::uint32_t SELECTED_UNPACKER = unpack_to_dest ? p_unpacr::UNP_DEST : p_unpacr::UNP_A;
    const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            if constexpr (unpack_to_dest)
            {
                // Isolates have no consumer, so clear the persisted wait mask rather than leaving UNP_DEST blocked.
                set_up_zero_dest_dvalid_handshake_for_unpack();
            }
            else
            {
                set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
            }
        }

        unsigned l1_addr_16B;
        if constexpr (UNPACKER_ENGINE_SEL == p_unpacr::UNP_B)
        {
            l1_addr_16B = L1_ADDRESS(buffer_B[0]);
        }
        else
        {
            l1_addr_16B = L1_ADDRESS(buffer_A[0]);
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;

        // compute_kernel_hw_startup configures both unpackers; pack_untilize_init then inits an unpack of one Dest section (section_tiles tiles).
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape_A);
        const std::uint32_t section_tiles    = rows_per_section * BLOCK_CT_DIM;
        if constexpr (unpack_to_dest)
        {
            _llk_unpack_dest_init_();
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack, tensor_shape_A, section_tiles);
        }
        else
        {
            _llk_unpack_unary_operand_init_<SELECTED_UNPACKER, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tensor_shape_A, section_tiles);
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
            if constexpr (!unpack_to_dest)
            {
                // Math consumes every tile in every block row.
                const std::uint32_t src_handshake_iters = LOOP_FACTOR * TILE_CNT;
                if constexpr (is_fp32_dest_acc_en)
                {
                    // 32-bit datacopy uses ELWADD and consumes both SrcA
                    // and the dummy SrcB produced by unpack.
                    _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(src_handshake_iters);
                }
                else
                {
                    _perf_unpack_loop_set_valid<true /*set_a*/, false /*set_b*/>(src_handshake_iters);
                }
            }
        }
        else if constexpr (unpack_to_dest && FULL_CT_DIM != BLOCK_CT_DIM)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    for (std::uint32_t col_block = 0; col_block < NUM_COL_BLOCKS; col_block++)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                        }
                        _llk_unpack_unary_operand_to_dest_tile_(
                            block_rt * FULL_CT_DIM + col_block * BLOCK_CT_DIM /*l1_tile_idx*/, 0 /*dst_tile_idx*/, tensor_shape_A);
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                        }
                    }
                }
            }
        }
        else if constexpr (unpack_to_dest)
        {
            const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape_A);
            if (rows_per_section == BLOCK_RT_DIM)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    }
                    _llk_unpack_unary_operand_to_dest_tile_(0 /*l1_tile_idx*/, 0 /*dst_tile_idx*/, tensor_shape_A);
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    }
                }
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt += rows_per_section)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                        }
                        _llk_unpack_unary_operand_to_dest_tile_(block_rt * BLOCK_CT_DIM /*l1_tile_idx*/, 0 /*dst_tile_idx*/, tensor_shape_A);
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                        }
                    }
                }
            }
        }
        else if constexpr (FULL_CT_DIM != BLOCK_CT_DIM)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    for (std::uint32_t col_block = 0; col_block < NUM_COL_BLOCKS; col_block++)
                    {
                        _llk_unpack_unary_operand_<SELECTED_UNPACKER>(block_rt * FULL_CT_DIM + col_block * BLOCK_CT_DIM /*l1_tile_idx*/, tensor_shape_A);
                    }
                }
            }
        }
        else
        {
            const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape_A);
            if (rows_per_section == BLOCK_RT_DIM)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    _llk_unpack_unary_operand_<SELECTED_UNPACKER>(0 /*l1_tile_idx*/, tensor_shape_A);
                }
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt += rows_per_section)
                    {
                        _llk_unpack_unary_operand_<SELECTED_UNPACKER>(block_rt * BLOCK_CT_DIM /*l1_tile_idx*/, tensor_shape_A);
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
#include "params.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    // Every thread opens both zones even when it has no work here: the rendezvous waits for all four.
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (!unpack_to_dest)
        {
            // PACK_ISOLATE measures pack without the
            // FPU→PACK dest-dvalid handshake (WH/BH style).
            if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
            {
                set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
            }
        }

        // compute_kernel_hw_startup, then pack_untilize_init's datacopy init (only its ALU config for unpack to dest).
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math));
        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math));
        if constexpr (!unpack_to_dest)
        {
            const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
            _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(tensor_shape, rows_per_section * BLOCK_CT_DIM);
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (!unpack_to_dest)
        {
            if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
            {
            }
            else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
            {
                constexpr std::uint32_t src_handshake_iters = LOOP_FACTOR * BLOCK_RT_DIM * FULL_CT_DIM;
                if constexpr (is_fp32_dest_acc_en)
                {
                    _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(src_handshake_iters);
                }
                else
                {
                    _perf_math_loop_clear_valid<true /*clear_a*/, false /*clear_b*/>(src_handshake_iters);
                }
            }
            else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
            {
                const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
                const std::uint32_t total_sections   = LOOP_FACTOR * (BLOCK_RT_DIM / rows_per_section) * (FULL_CT_DIM / BLOCK_CT_DIM);
                for (std::uint32_t section = 0; section < total_sections; section++)
                {
                    _llk_math_eltwise_unary_datacopy_(0 /*tile_idx*/);
                }
            }
            else
            {
                const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
                const std::uint32_t total_sections   = LOOP_FACTOR * (BLOCK_RT_DIM / rows_per_section) * (FULL_CT_DIM / BLOCK_CT_DIM);
                for (std::uint32_t section = 0; section < total_sections; section++)
                {
                    _llk_math_wait_for_dest_available_();
                    _llk_math_eltwise_unary_datacopy_(0 /*tile_idx*/);
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            // Math owns each Dest section and lends it to the unpack-to-dest copy.
            const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
            const std::uint32_t total_sections   = LOOP_FACTOR * (BLOCK_RT_DIM / rows_per_section) * NUM_COL_BLOCKS;
            for (std::uint32_t section = 0; section < total_sections; section++)
            {
                _llk_math_wait_for_dest_available_();
                _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "cpack_common.h"
#include "llk_pack_common.h"
#include "llk_pack_untilize.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_pack_dest_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        // Match WH/BH PACK_ISOLATE: no math↔pack handshake;
        // pack from whatever is in dest.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        if (_llk_pack_untilize_is_strided_<NARROW_ROW>(tensor_shape))
        {
            // PACR_STRIDE quirk: it indexes L1 rows as tiles, so the BD is built with y_dim = 1.
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0, ckernel::trisc::L1AccessMode::Strided>(
                tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        }
        else
        {
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0, ckernel::trisc::L1AccessMode::Continuous>(
                tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        }

        const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
        const std::uint32_t mop_rt_dim       = NARROW_ROW ? 1 : _llk_pack_untilize_mop_rt_dim_<FULL_CT_DIM, BLOCK_CT_DIM>(tensor_shape, rows_per_section);
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_untilize_init_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW, ROW_NUM_DATUMS>(
            bfd_pack, tensor_shape, static_cast<DataFormat>(formats.pack_dst), NARROW_ROW ? 1 : mop_rt_dim);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        // _llk_pack_untilize_ packs one block of BLOCK_CT_DIM tiles at a time; block_c steps its L1 column.
        const std::uint32_t y_stride_external = FULL_CT_DIM * tensor_shape.num_faces_r_dim * tensor_shape.face_r_dim;

        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
            const std::uint32_t mop_rt_dim       = NARROW_ROW ? 1 : _llk_pack_untilize_mop_rt_dim_<FULL_CT_DIM, BLOCK_CT_DIM>(tensor_shape, rows_per_section);
            // No dest-dvalid section_done: WH/BH isolate packs without math handshake.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t y = 0; y < BLOCK_RT_DIM; y += rows_per_section)
                {
                    if (!NARROW_ROW && mop_rt_dim > 1)
                    {
                        _llk_pack_untilize_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW>(0 /*dest_idx*/, y * y_stride_external /*l1_tile_idx*/, tensor_shape, mop_rt_dim);
                    }
                    else
                    {
                        for (std::uint32_t r = 0; r < rows_per_section; r++)
                        {
                            for (std::uint32_t block_c = 0; block_c < NUM_COL_BLOCKS; block_c++)
                            {
                                _llk_pack_untilize_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW>(
                                    r * BLOCK_CT_DIM /*dest_idx*/, (y + r) * y_stride_external + block_c * BLOCK_CT_DIM /*l1_tile_idx*/, tensor_shape);
                            }
                        }
                    }
                }
            }
        }
        else if constexpr (FULL_CT_DIM != BLOCK_CT_DIM)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t y = 0; y < BLOCK_RT_DIM; y++)
                {
                    for (std::uint32_t col_block = 0; col_block < NUM_COL_BLOCKS; col_block++)
                    {
                        _llk_packer_wait_for_math_done_();
                        _llk_pack_untilize_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW>(0 /*dest_idx*/, y * y_stride_external + col_block * BLOCK_CT_DIM /*l1_tile_idx*/, tensor_shape);
                        _llk_pack_dest_semaphore_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else
        {
            const std::uint32_t rows_per_section = pack_untilize_section_rows<dest_sync, is_fp32_dest_acc_en, BLOCK_RT_DIM, BLOCK_CT_DIM, FULL_CT_DIM>(tensor_shape);
            const std::uint32_t mop_rt_dim       = NARROW_ROW ? 1 : _llk_pack_untilize_mop_rt_dim_<FULL_CT_DIM, BLOCK_CT_DIM>(tensor_shape, rows_per_section);
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t y = 0; y < BLOCK_RT_DIM; y += rows_per_section)
                {
                    _llk_packer_wait_for_math_done_();
                    if (mop_rt_dim > 1)
                    {
                        _llk_pack_untilize_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW>(0 /*dest_idx*/, y * y_stride_external /*l1_tile_idx*/, tensor_shape, mop_rt_dim);
                    }
                    else
                    {
                        for (std::uint32_t r = 0; r < rows_per_section; r++)
                        {
                            _llk_pack_untilize_<FULL_CT_DIM, BLOCK_CT_DIM, NARROW_ROW>(r * BLOCK_CT_DIM /*dest_idx*/, (y + r) * y_stride_external /*l1_tile_idx*/, tensor_shape);
                        }
                    }
                    _llk_pack_dest_semaphore_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
