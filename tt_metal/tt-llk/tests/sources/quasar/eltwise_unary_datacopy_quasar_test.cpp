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

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT           = params.TILE_CNT;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                = params.buffer_A;
    const Operand& buffer_B                = params.buffer_B;
#endif
    const std::uint32_t num_blocks     = static_cast<std::uint32_t>(NUM_BLOCKS);
    const std::uint32_t tiles_in_block = static_cast<std::uint32_t>(NUM_TILES_IN_BLOCK);

    {
        START_PERF_MEASURE("INIT")
        const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

        unsigned l1_addr_16B;
        if constexpr (UNPACKER_ENGINE_SEL == p_unpacr::UNP_B)
        {
            l1_addr_16B = L1_ADDRESS(buffer_B[0]);
        }
        else
        {
            l1_addr_16B = L1_ADDRESS(buffer_A[0]);
        }

        // Record the descriptor under the engine UNPACKER_ENGINE_SEL actually drives (UNP_B -> UNPACR1/Unp1).
        constexpr auto unp_res = (UNPACKER_ENGINE_SEL == p_unpacr::UNP_B) ? ckernel::trisc::BFD_ID_UNP1 : ckernel::trisc::BFD_ID_UNP0;
        ckernel::trisc::program_bfd<unp_res>(tensor_shape_A, l1_addr_16B, formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = unp_res;

        if constexpr (is_fp32_dest_acc_en)
        {
            _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
                static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        }
        else
        {
            _llk_unpack_configure_unary_<UNPACKER_ENGINE_SEL>(static_cast<DataFormat>(formats.unpack_A_dst));
        }

        // One unpack MOP run covers the whole block (MOP outer loop = tiles_in_block, L1 tile idx auto-increments).
        _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tensor_shape_A, tiles_in_block);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            const std::uint32_t src_handshake_iters = LOOP_FACTOR * TILE_CNT;
            if constexpr (is_fp32_dest_acc_en)
            {
                // 32-bit datacopy uses ELWADD and consumes both the selected
                // source and the dummy source produced by unpack.
                _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(src_handshake_iters);
            }
            else if constexpr (DATA_COPY_TYPE == DataCopyType::A2D)
            {
                _perf_unpack_loop_set_valid<true /*set_a*/, false /*set_b*/>(src_handshake_iters);
            }
            else
            {
                _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(src_handshake_iters);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(block * tiles_in_block /*l1_tile_idx*/, tensor_shape_A);
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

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
    const std::uint32_t TILE_CNT           = params.TILE_CNT;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t DST_INDEX          = params.DST_INDEX;
#endif
    const std::uint32_t num_blocks          = static_cast<std::uint32_t>(NUM_BLOCKS);
    const std::uint32_t tiles_in_block      = static_cast<std::uint32_t>(NUM_TILES_IN_BLOCK);
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    // Small tiles (<64 padded rows, e.g. 1x32/16x16/32x16) copy the whole block with one MOP run; per-tile MOP launches
    // dominate there. Large 32x32 tiles keep the per-tile route. COPY_BLOCK always mirrors the production block route (per-tile
    // _llk_math_eltwise_unary_datacopy_ launches with a single-tile init), so it never takes the block-wide MOP.
    // 32-bit Dest B2D 32x32 also takes the block route: it drops the per-tile Dest-address write and counter reset between tiles.
    constexpr std::uint32_t FULL_TILE_PADDED_ROWS = ckernel::MAX_NUM_FACES * ckernel::MAX_FACE_R_DIM;
    // One-face Nx16 tiles (N < 16) stay on the per-tile route: block-wide MOP is not valid for their 8-row Dest slot.
    const bool single_face_nx16 = tensor_shape.total_num_faces() == 1 && tensor_shape.face_r_dim < ckernel::MAX_FACE_R_DIM;
    const bool block_mop        = !COPY_BLOCK && !single_face_nx16 && ((padded_tile_rows(tensor_shape) < FULL_TILE_PADDED_ROWS) || (is_fp32_dest_acc_en && DATA_COPY_TYPE == DataCopyType::B2D));
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            // Math isolate requires FPU destination ownership.
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        DataFormat src_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

        // block_mop (small tiles or 32-bit B2D): one math MOP run copies the whole block (dest advances contiguously across tiles).
        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(tensor_shape, block_mop ? tiles_in_block : 1U);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        void datacopy_tiles(RUNTIME_PARAMETERS params, std::uint32_t dst_index, std::uint32_t ntiles, bool block_mop); // defined after the pack kernel
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            const std::uint32_t src_handshake_iters = LOOP_FACTOR * TILE_CNT;
            if constexpr (is_fp32_dest_acc_en)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(src_handshake_iters);
            }
            else if constexpr (DATA_COPY_TYPE == DataCopyType::A2D)
            {
                _perf_math_loop_clear_valid<true /*clear_a*/, false /*clear_b*/>(src_handshake_iters);
            }
            else
            {
                _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(src_handshake_iters);
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    for (std::uint32_t i = 0; i < ((block_mop || COPY_BLOCK) ? 1U : tiles_in_block); ++i)
                    {
                        datacopy_tiles(params, DST_INDEX + i, tiles_in_block, block_mop);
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
                    for (std::uint32_t i = 0; i < ((block_mop || COPY_BLOCK) ? 1U : tiles_in_block); ++i)
                    {
                        datacopy_tiles(params, DST_INDEX + i, tiles_in_block, block_mop);
                    }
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

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t DST_INDEX          = params.DST_INDEX;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
    const std::uint32_t num_blocks     = static_cast<std::uint32_t>(NUM_BLOCKS);
    const std::uint32_t tiles_in_block = static_cast<std::uint32_t>(NUM_TILES_IN_BLOCK);

    // SyncHalf: the final PACR of each block releases Dest inline (ClrDatValid), no STALLWAIT/ZEROACC/CLEARDVALID.
    constexpr bool inline_pack_clr_dvalid = (PERF_RUN_TYPE == PerfRunType::L1_TO_L1) && (dest_sync == DstSync::SyncHalf);
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }
        // PACK_ISOLATE packs without a math↔pack handshake.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_A, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape_A, tiles_in_block, inline_pack_clr_dvalid);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // No dest-dvalid section_done: WH/BH isolate packs without math handshake.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_pack_(DST_INDEX, block * tiles_in_block /*start_l1_tile_idx*/, tensor_shape_A);
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    _llk_pack_(DST_INDEX, block * tiles_in_block /*start_l1_tile_idx*/, tensor_shape_A);
                    if constexpr (!inline_pack_clr_dvalid)
                    {
                        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif

#ifdef LLK_TRISC_MATH
// Per-tile route, or with COPY_BLOCK the block route: one call per block that issues the datacopy for ntiles consecutive
// Dest tiles starting at dst_index. COPY_BLOCK mirrors llk_math_eltwise_unary_datacopy_block_route (llk_math_unary_datacopy_api.h)
// for an A2D copy without broadcast and without unpack-to-dest: a Dest range check, then _llk_math_eltwise_unary_datacopy_ per tile.
// Without COPY_BLOCK, small tiles and 32-bit B2D blocks (block_mop) arrive once per block and run the block-wide MOP with ntiles tiles.
__attribute__((always_inline)) inline void datacopy_tiles(
    [[maybe_unused]] RUNTIME_PARAMETERS params, const std::uint32_t dst_index, [[maybe_unused]] const std::uint32_t ntiles, [[maybe_unused]] const bool block_mop)
{
    if constexpr (COPY_BLOCK)
    {
        LLK_ASSERT((dst_index + ntiles <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en>()), "datacopy block: dst range exceeds dest capacity");
        if (!block_mop)
        {
            for (std::uint32_t tile = dst_index; tile < dst_index + ntiles; tile++)
            {
                _llk_math_eltwise_unary_datacopy_(tile);
            }
            return;
        }
    }
    _llk_math_eltwise_unary_datacopy_(dst_index);
}
#endif
