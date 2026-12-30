// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SDPA blocked bcast-col SUB with SrcB reuse (Quasar).
//
// A dest section holds BLOCK_RT_DIM rows of ct_dim column tiles (NUM_TILES_IN_BLOCK = BLOCK_RT_DIM * ct_dim);
// NUM_BLOCKS sections span the ct_dim * NUM_BLOCKS columns of srcA. Per row, UNPACK unpacks ONE SrcB tile
// (srcB tile r) in COL layout and holds it, then the row's ct_dim SrcA column tiles; MATH subtracts the held
// SrcB from each SrcA tile into dest slots from r * ct_dim. This is SDPA's softmax sub block: sbh rows of sbw
// tiles per tile_regs_acquire.
//
// L1_TO_L1 repeats the functional run LOOP_FACTOR times; the inits run once, in INIT, so TILE_LOOP measures
// only the per-row calls. REINIT_PER_BLOCK repeats, per dest section inside TILE_LOOP, what SDPA's
// sub_bcast_cols_init_short_custom runs before every block: the unpack buffer descriptors and init, and the
// math ALU config and init. An isolate run type keeps
// the measured thread's loop as is and stubs out the other threads.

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
#include "experimental/llk_unpack_AB_sub_bcast_col_custom.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_RT_DIM             = params.BLOCK_RT_DIM;
    const std::uint32_t INPUT_NUM_BLOCKS         = params.INPUT_NUM_BLOCKS;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK = params.INPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                      = params.buffer_A;
    const Operand& buffer_B                      = params.buffer_B;
#endif
    const auto tensor_shape        = TENSOR_SHAPE_FROM_PARAMS(params);
    const std::uint32_t ct_dim     = INPUT_NUM_TILES_IN_BLOCK / BLOCK_RT_DIM;
    const std::uint32_t num_blocks = static_cast<std::uint32_t>(INPUT_NUM_BLOCKS);
    // srcA is BLOCK_RT_DIM tile rows of ct_dim * num_blocks column tiles, tilized row by row.
    const std::uint32_t full_ct_dim = ct_dim * num_blocks;

    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;

    {
        START_PERF_MEASURE("INIT")
        set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();

        ckernel::trisc::program_bfd<bfd_a>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        ckernel::trisc::program_bfd<bfd_b>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);

        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst));

        _llk_unpack_AB_sub_bcast_col_init_custom_(tensor_shape);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // Idle: pack runs on its own.
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Stand-in for unpack: per row, the held SrcB once, then one SrcA dvalid per column tile
            // (the real unpack raises one per tile, on its last UNPACR).
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    for (std::uint32_t row = 0; row < BLOCK_RT_DIM; row++)
                    {
                        // Per tile, not per face: the LLK raises one SrcA dvalid per tile.
                        perf_unpack_set_srcb_once_then_srca_per_face(1 /*srcb_once_count*/, ct_dim /*srca_per_face_count*/);
                    }
                }
            }
        }
        else // UNPACK_ISOLATE, L1_TO_L1
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    if constexpr (REINIT_PER_BLOCK)
                    {
                        ckernel::trisc::program_bfd<bfd_a>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
                        ckernel::trisc::program_bfd<bfd_b>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
                        _llk_unpack_AB_sub_bcast_col_init_custom_(tensor_shape);
                    }
                    for (std::uint32_t row = 0; row < BLOCK_RT_DIM; row++)
                    {
                        // Row r reads srcB tile r and this block's ct_dim srcA tiles of tile row r.
                        _llk_unpack_AB_sub_bcast_col_custom_(
                            bfd_a, bfd_b, (row * full_ct_dim) + (block * ct_dim) /*start_l1_tile_idx_0*/, row /*start_l1_tile_idx_1*/, ct_dim, tensor_shape);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_eltwise_binary_custom.h"
#include "llk_math_common.h"
#include "params.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_RT_DIM              = params.BLOCK_RT_DIM;
    const std::uint32_t OUTPUT_NUM_BLOCKS         = params.OUTPUT_NUM_BLOCKS;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
#endif
    const auto tensor_shape        = TENSOR_SHAPE_FROM_PARAMS(params);
    const std::uint32_t ct_dim     = OUTPUT_NUM_TILES_IN_BLOCK / BLOCK_RT_DIM;
    const std::uint32_t num_blocks = static_cast<std::uint32_t>(OUTPUT_NUM_BLOCKS);
    const DataFormat math_format   = static_cast<DataFormat>(formats.math);

    {
        START_PERF_MEASURE("INIT")
        // End-to-end and math-isolate runs require FPU destination ownership.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);

        _llk_math_eltwise_binary_init_custom_<ELTWISE_BINARY_OP, BROADCAST_TYPE>(tensor_shape);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // Idle: pack runs on its own.
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Stand-in for math: per row, clear SrcA once per column tile (CLR_A), then the held SrcB once (CLR_B).
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    for (std::uint32_t row = 0; row < BLOCK_RT_DIM; row++)
                    {
                        // Per tile, not per face: the LLK raises one SrcA dvalid per tile.
                        perf_math_clear_srca_per_face_then_srcb_once(ct_dim /*srca_per_face_count*/, 1 /*srcb_once_count*/);
                    }
                }
            }
        }
        else // MATH_ISOLATE, L1_TO_L1
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    if constexpr (REINIT_PER_BLOCK)
                    {
                        _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);
                        _llk_math_eltwise_binary_init_custom_<ELTWISE_BINARY_OP, BROADCAST_TYPE>(tensor_shape);
                    }
                    for (std::uint32_t row = 0; row < BLOCK_RT_DIM; row++)
                    {
                        _llk_math_sub_bcast_cols_reuse_custom_(ct_dim, tensor_shape, row * ct_dim /*dst_index*/);
                    }
                    // MATH_ISOLATE runs the block without the Dest handshake with the idle pack.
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
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_RT_DIM              = params.BLOCK_RT_DIM;
    const std::uint32_t OUTPUT_NUM_BLOCKS         = params.OUTPUT_NUM_BLOCKS;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res                     = params.buffer_Res;
#endif
    const auto tensor_shape         = TENSOR_SHAPE_FROM_PARAMS(params);
    const std::uint32_t ct_dim      = OUTPUT_NUM_TILES_IN_BLOCK / BLOCK_RT_DIM;
    const std::uint32_t num_blocks  = static_cast<std::uint32_t>(OUTPUT_NUM_BLOCKS);
    const std::uint32_t full_ct_dim = ct_dim * num_blocks;

    constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;

    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE: no math-to-pack dest-dvalid handshake. Clear the wait mask explicitly, because CFG
        // state can persist across run types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }

        ckernel::trisc::program_bfd<bfd_pack>(tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape, 1 /*num_tiles_per_pack*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Idle: unpack and math run without pack.
        }
        else // PACK_ISOLATE, L1_TO_L1
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < num_blocks; block++)
                {
                    for (std::uint32_t row = 0; row < BLOCK_RT_DIM; row++)
                    {
                        for (std::uint32_t tile = 0; tile < ct_dim; tile++)
                        {
                            // Dest slot r * ct_dim + c holds result tile (r, block * ct_dim + c).
                            _llk_pack_((row * ct_dim) + tile, (row * full_ct_dim) + (block * ct_dim) + tile, tensor_shape);
                        }
                    }
                    // PACK_ISOLATE packs without the math handshake, so it does not release the section.
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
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
