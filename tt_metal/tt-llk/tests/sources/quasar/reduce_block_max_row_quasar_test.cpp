// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Standalone tt-llk test for the experimental Quasar block reduce_max_row kernel. Drives the LLK
// lib directly. Each block of REDUCE_BLOCK_CT_DIM operand tiles is row-max reduced into a single
// result tile. One Dest section holds REDUCE_ROWS_PER_DEST blocks (block r -> DEST[r]), as the
// Quasar SDPA reduce_c does; NUM_BLOCKS sections run back to back.
//
// After the reduce, the uninit runs in its own UNINIT zone. In L1_TO_L1 a follow-on datacopy of the
// operand tile at index TILE_CNT then checks that the uninit restored the state the reduce changed:
// its unpack programs only the plain MOP and leaves the UNPACKER0 transpose bit alone, and its pack
// packs a full tile, so a transpose bit or REDUCE_ROW pack mask left set corrupts that tile.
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
#include "tensor_shape.h"

// The idle SFPU TRISC also opens this kernel's UNINIT zone.
#define SFPU_STUB_UNINIT_ZONE
#include "sfpu_stub.h"

// build.h (params.h) names p_unpacr unqualified.
using namespace ckernel;
#include "params.h"

// Math and pack use the block index as the DEST tile index, and neither the reduce LLKs nor _llk_pack_
// bounds-check it. Keep all of a section's reduces inside one Dest section.
static_assert(
    REDUCE_ROWS_PER_DEST >= 1 &&
        REDUCE_ROWS_PER_DEST <= ckernel::trisc::get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, ckernel::trisc::DstTileShape::Tile32x32>(),
    "REDUCE_ROWS_PER_DEST must fit in one dest section");

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "experimental/llk_unpack_AB_reduce_runtime_custom.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t REDUCE_BLOCK_CT_DIM = params.REDUCE_BLOCK_CT_DIM;
    const std::uint32_t TILE_CNT            = params.TILE_CNT;
    const Operand& buffer_A                 = params.buffer_A;
    const Operand& buffer_B                 = params.buffer_B;
    const std::uint32_t NUM_BLOCKS          = params.NUM_BLOCKS;
#endif
    const auto tensor_shape_A        = TENSOR_SHAPE_FROM_PARAMS(params);
    constexpr std::uint8_t bfd_a     = ckernel::trisc::BFD_ID_UNP0;
    constexpr std::uint8_t bfd_b     = ckernel::trisc::BFD_ID_UNP1;
    const std::uint32_t num_faces    = tensor_shape_A.total_num_faces();
    const std::uint32_t total_blocks = LOOP_FACTOR * NUM_BLOCKS * REDUCE_ROWS_PER_DEST;

    {
        START_PERF_MEASURE("INIT")
        // Program the fixed buffer descriptor of each unpacker
        // (SrcA operand tiles -> Unp0/UNPACR0, SrcB scaler face -> Unp1/UNPACR1).
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape_A, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);

        // Configure unpacker engines with their SrcReg (destination) formats.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst));

        _llk_unpack_AB_reduce_block_max_row_init_runtime_(REDUCE_BLOCK_CT_DIM, false /*respect_trigger*/, bfd_a, bfd_b, tensor_shape_A);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Per block the real unpack posts the scaler SrcB once, then SrcA once per face of every tile.
            for (std::uint32_t block = 0; block < total_blocks; ++block)
            {
                perf_unpack_set_srcb_once_then_srca_per_face(1 /*srcb_once_count*/, REDUCE_BLOCK_CT_DIM * num_faces /*srca_per_face_count*/);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                // Block r of section s is REDUCE_BLOCK_CT_DIM contiguous operand tiles; the scaler is tile 0 of B.
                for (std::uint32_t section = 0; section < NUM_BLOCKS; ++section)
                {
                    for (std::uint32_t row = 0; row < REDUCE_ROWS_PER_DEST; ++row)
                    {
                        const std::uint32_t operand_tile = (section * REDUCE_ROWS_PER_DEST + row) * REDUCE_BLOCK_CT_DIM;
                        _llk_unpack_AB_reduce_block_max_row_runtime_(REDUCE_BLOCK_CT_DIM, operand_tile, 0 /*scaler tile*/, bfd_b, tensor_shape_A);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        ZONE_SCOPED("UNINIT")
        _llk_unpack_AB_reduce_block_max_row_uninit_runtime_();
    }

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        // Follow-on: program only the plain unary MOP, not _llk_unpack_unary_operand_init_, which would
        // rewrite the transpose bit itself. The datacopy then reads the tile untransposed only if the
        // uninit cleared the bit.
        if (num_faces == NUM_FACES || num_faces == 1)
        {
            _llk_unpack_unary_operand_mop_config_<p_unpacr::UNP_A, is_fp32_dest_acc_en>(bfd_a, 1 /*num_tiles*/);
        }
        else
        {
            _llk_unpack_unary_operand_variable_tile_size_mop_config_<p_unpacr::UNP_A, is_fp32_dest_acc_en>(bfd_a, 1 /*num_tiles*/, tensor_shape_A);
        }
        _llk_unpack_unary_operand_<p_unpacr::UNP_A>(TILE_CNT /*l1_tile_idx*/, tensor_shape_A);
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_reduce_runtime_custom.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t REDUCE_BLOCK_CT_DIM = params.REDUCE_BLOCK_CT_DIM;
    const std::uint32_t NUM_BLOCKS          = params.NUM_BLOCKS;
#endif
    const auto tensor_shape_A        = TENSOR_SHAPE_FROM_PARAMS(params);
    const std::uint32_t num_faces    = tensor_shape_A.total_num_faces();
    const std::uint32_t total_blocks = LOOP_FACTOR * NUM_BLOCKS * REDUCE_ROWS_PER_DEST;

    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE and UNPACK_ISOLATE leave math out of the FPU -> PACK chain.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        DataFormat src_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

        _llk_math_reduce_block_max_row_init_runtime_<is_fp32_dest_acc_en>(REDUCE_BLOCK_CT_DIM, tensor_shape_A);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Per block the real reduce clears SrcA once per face of every tile, then the scaler SrcB once.
            for (std::uint32_t block = 0; block < total_blocks; ++block)
            {
                perf_math_clear_srca_per_face_then_srcb_once(REDUCE_BLOCK_CT_DIM * num_faces /*srca_per_face_count*/, 1 /*srcb_once_count*/);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t section = 0; section < NUM_BLOCKS; ++section)
                {
                    // Back-to-back block reduces into consecutive DEST tiles inside one section.
                    for (std::uint32_t row = 0; row < REDUCE_ROWS_PER_DEST; ++row)
                    {
                        _llk_math_reduce_block_max_row_runtime_<is_fp32_dest_acc_en>(row /*dst_index*/, tensor_shape_A);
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
    {
        ZONE_SCOPED("UNINIT")
        _llk_math_reduce_block_max_row_uninit_runtime_<is_fp32_dest_acc_en>();
    }

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        // Follow-on datacopy of the one tile unpack delivers (one SrcA dvalid per tile).
        _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(
            num_faces * tensor_shape_A.face_r_dim /*num_rows_per_matrix*/, 1 /*num_matrices*/);
        _llk_math_eltwise_unary_datacopy_(0 /*tile_idx*/);
        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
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
    const Operand& buffer_Res       = params.buffer_Res;
    const std::uint32_t NUM_BLOCKS  = params.NUM_BLOCKS;
#endif
    const auto tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE packs alone; clear the wait mask, since CFG can persist across run types.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }

        // Program the pack buffer descriptor from the per-TRISC BFD partition (Pack0 -> PACR0).
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_A, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape_A, 1 /*num_tiles_per_pack*/);
        _llk_pack_reduce_mask_config_<ReduceDim::REDUCE_ROW>(tensor_shape_A);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                // One result tile per block: block r's row maxima are in DEST[r].
                for (std::uint32_t section = 0; section < NUM_BLOCKS; ++section)
                {
                    for (std::uint32_t row = 0; row < REDUCE_ROWS_PER_DEST; ++row)
                    {
                        _llk_pack_(row /*start_math_dest_tile_idx*/, section * REDUCE_ROWS_PER_DEST + row /*start_l1_tile_idx*/, tensor_shape_A);
                    }
                    if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
                    {
                        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        ZONE_SCOPED("UNINIT")
        _llk_pack_reduce_mask_clear_();
    }

    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        // Follow-on datacopy tile, packed in full after the result tiles.
        _llk_pack_(0 /*start_math_dest_tile_idx*/, NUM_BLOCKS * REDUCE_ROWS_PER_DEST /*start_l1_tile_idx*/, tensor_shape_A);
        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
    }
}
#endif
