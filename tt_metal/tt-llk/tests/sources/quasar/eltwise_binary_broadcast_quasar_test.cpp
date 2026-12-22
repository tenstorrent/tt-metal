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

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_binary_broadcast_operands.h"
#include "llk_unpack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT                 = params.TILE_CNT;
    const std::uint32_t NUM_BLOCKS               = params.NUM_BLOCKS;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK = params.INPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_A                      = params.buffer_A;
    const Operand& buffer_B                      = params.buffer_B;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    const std::uint32_t num_faces           = tensor_shape.total_num_faces();
    const std::uint32_t tiles_in_block      = INPUT_NUM_TILES_IN_BLOCK;

    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::UNPACK>();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_B_dst));
        _llk_unpack_binary_broadcast_operands_init_<BROADCAST_TYPE>(bfd_a, bfd_b, tensor_shape, 1 /*num_tiles*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            const std::uint32_t srcb_dvalids_per_tile =
                (BROADCAST_TYPE == BroadcastType::SCALAR || unpack_row_one_post<BROADCAST_TYPE>(tensor_shape)) ? 1u : num_faces;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
                {
                    // Real broadcast unpack emits SrcA once, then SrcB once
                    // per broadcast face. Combining these handshakes blocks
                    // the second SrcB face while SrcA remains valid.
                    _perf_unpack_loop_set_valid<true /*set_a*/, false /*set_b*/>(1 /*iterations*/);
                    _perf_unpack_loop_set_valid<false /*set_a*/, true /*set_b*/>(srcb_dvalids_per_tile);
                }
            }
        }
        else // UNPACK_ISOLATE, L1_TO_L1
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; block++)
                {
                    // The *_tiles_bcast calls unpack one tile per call.
                    for (std::uint32_t tile = 0; tile < tiles_in_block; tile++)
                    {
                        const std::uint32_t l1_tile_idx = block * tiles_in_block + tile;
                        _llk_unpack_binary_broadcast_operands_(l1_tile_idx /*start_l1_tile_idx_0*/, l1_tile_idx /*start_l1_tile_idx_1*/, tensor_shape);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_eltwise_binary_broadcast.h"
#include "params.h"

using namespace ckernel;

#ifdef MATH_TILE_SHAPE_COMPILE_TIME
// As production's get_operand_tensor_shape: compile-time values from the IN_TILE_DIMS constants,
// and each API call builds its own copy.
constexpr ckernel::TensorShape math_tile_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
// Unpack and pack read the shape from the test parameters, so the two must agree:
// a num_faces mismatch hangs on the unpack dvalid count, a face_r_dim mismatch skews the numbers.
#ifdef SPEED_OF_LIGHT
static_assert(
    math_tile_shape == ckernel::make_tensor_shape(TEST_FACE_R_DIM, TEST_FACE_C_DIM, num_faces_r_dim_A, num_faces_c_dim_A),
    "the math tile shape must equal the tile shape the unpack and pack threads read");
#endif
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_CNT                  = params.TILE_CNT;
    const std::uint32_t NUM_BLOCKS                = params.NUM_BLOCKS;
    const std::uint32_t INPUT_NUM_TILES_IN_BLOCK  = params.INPUT_NUM_TILES_IN_BLOCK;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
#endif
#ifdef MATH_TILE_SHAPE_COMPILE_TIME
#ifndef SPEED_OF_LIGHT
    // A SPEED_OF_LIGHT build checks this at compile time, beside math_tile_shape.
    // The check runs before the INIT zone, so it is not timed.
    LLK_ASSERT(math_tile_shape == TENSOR_SHAPE_FROM_PARAMS(params), "the math tile shape must equal the tile shape the unpack and pack threads read");
#endif
    const std::uint32_t num_faces = math_tile_shape.total_num_faces();
#else
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
    const std::uint32_t num_faces           = tensor_shape.total_num_faces();
#endif
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
#ifdef MATH_TILE_SHAPE_COMPILE_TIME
        const ckernel::TensorShape tensor_shape = math_tile_shape;
#endif
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Math isolate requires FPU destination ownership.
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        DataFormat math_format = static_cast<DataFormat>(MATH_SRC_A_FORMAT);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, static_cast<DataFormat>(MATH_SRC_B_FORMAT));

        _llk_math_eltwise_binary_broadcast_init_<ELTWISE_BINARY_OP, BROADCAST_TYPE, MATH_FIDELITY>(
            static_cast<DataFormat>(MATH_SRC_A_FORMAT), static_cast<DataFormat>(MATH_SRC_B_FORMAT), tensor_shape, ACC_TO_DEST);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
#ifdef MATH_TILE_SHAPE_COMPILE_TIME
            const bool srcb_one_post = broadcast_row_one_post<BROADCAST_TYPE>(math_tile_shape);
#else
            const bool srcb_one_post = broadcast_row_one_post<BROADCAST_TYPE>(tensor_shape);
#endif
            const std::uint32_t srcb_only_clears = (BROADCAST_TYPE == BroadcastType::SCALAR || srcb_one_post) ? 0u : num_faces - 1u;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t tile = 0; tile < TILE_CNT; tile++)
                {
                    // ROW/COL math clears SrcB after each non-final face,
                    // then clears SrcA and the final SrcB together.
                    _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(srcb_only_clears);
                    _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(1 /*iterations*/);
                }
            }
        }
        else
        {
            // acc_to_dest folds num_tiles_per_accum input tiles into one dest tile.
            // Blocks that overflow dest switch banks between sections.
            const std::uint32_t num_tiles_per_accum = INPUT_NUM_TILES_IN_BLOCK / OUTPUT_NUM_TILES_IN_BLOCK;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; block++)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_();
                    }
                    for (std::uint32_t dest_idx = 0; dest_idx < OUTPUT_NUM_TILES_IN_BLOCK; ++dest_idx)
                    {
                        for (std::uint32_t tile = 0; tile < num_tiles_per_accum; ++tile)
                        {
                            _llk_math_eltwise_binary_broadcast_(dest_idx);
                        }
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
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
    const std::uint32_t NUM_BLOCKS                = params.NUM_BLOCKS;
    const std::uint32_t OUTPUT_NUM_TILES_IN_BLOCK = params.OUTPUT_NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res                     = params.buffer_Res;
#endif
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);

    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE: no math↔pack dest-dvalid handshake.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape, 1 /*num_tiles*/);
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
                for (std::uint32_t block = 0; block < NUM_BLOCKS; block++)
                {
                    for (std::uint32_t i = 0; i < OUTPUT_NUM_TILES_IN_BLOCK; ++i)
                    {
                        _llk_pack_(i /*start_math_dest_tile_idx*/, block * OUTPUT_NUM_TILES_IN_BLOCK + i /*start_l1_tile_idx*/, tensor_shape);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block = 0; block < NUM_BLOCKS; block++)
                {
                    _llk_packer_wait_for_math_done_();
                    for (std::uint32_t i = 0; i < OUTPUT_NUM_TILES_IN_BLOCK; ++i)
                    {
                        _llk_pack_(i /*start_math_dest_tile_idx*/, block * OUTPUT_NUM_TILES_IN_BLOCK + i /*start_l1_tile_idx*/, tensor_shape);
                    }
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }

        PROFILER_SYNC();
    }
}

#endif
