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
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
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

        _llk_unpack_unary_operand_init_<UNPACKER_ENGINE_SEL, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tensor_shape_A, 1 /*num_tiles*/);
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
                    // copy_block unpacks one tile per call.
                    for (std::uint32_t tile = 0; tile < tiles_in_block; tile++)
                    {
                        _llk_unpack_unary_operand_<UNPACKER_ENGINE_SEL>(block * tiles_in_block + tile /*l1_tile_idx*/, tensor_shape_A);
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
#include "llk_math_eltwise_unary_datacopy.h"
#include "params.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t TILE_CNT           = params.TILE_CNT;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t num_faces          = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM    = params.TEST_FACE_R_DIM;
    const std::uint32_t DST_INDEX          = params.DST_INDEX;
#endif
    const std::uint32_t num_blocks     = static_cast<std::uint32_t>(NUM_BLOCKS);
    const std::uint32_t tiles_in_block = static_cast<std::uint32_t>(NUM_TILES_IN_BLOCK);
    {
        START_PERF_MEASURE("INIT")
        // End-to-end and math-isolate runs require FPU destination ownership.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        DataFormat src_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(src_format, src_format);

        _llk_math_eltwise_unary_datacopy_init_<DATA_COPY_TYPE, is_fp32_dest_acc_en>(num_faces * TEST_FACE_R_DIM /*num_rows_per_matrix*/, 1 /*num_matrices*/);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        void datacopy_tiles(RUNTIME_PARAMETERS params, std::uint32_t dst_index, std::uint32_t ntiles); // defined after the pack kernel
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
                    for (std::uint32_t i = 0; i < (COPY_BLOCK ? 1U : tiles_in_block); ++i)
                    {
                        datacopy_tiles(params, DST_INDEX + i, tiles_in_block);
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
                    for (std::uint32_t i = 0; i < (COPY_BLOCK ? 1U : tiles_in_block); ++i)
                    {
                        datacopy_tiles(params, DST_INDEX + i, tiles_in_block);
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
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t NUM_BLOCKS         = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t DST_INDEX          = params.DST_INDEX;
    const Operand& buffer_Res              = params.buffer_Res;
#endif
    const std::uint32_t num_blocks     = static_cast<std::uint32_t>(NUM_BLOCKS);
    const std::uint32_t tiles_in_block = static_cast<std::uint32_t>(NUM_TILES_IN_BLOCK);

    {
        START_PERF_MEASURE("INIT")
        // PACK_ISOLATE packs without a math↔pack handshake.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }

        const ckernel::TensorShape tensor_shape_A = TENSOR_SHAPE_FROM_PARAMS(params);

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(tensor_shape_A, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, tensor_shape_A, tiles_in_block);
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
                    _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}
#endif

#ifdef LLK_TRISC_MATH
#ifdef COPY_BLOCK_METAL_API
// Only the COPY_BLOCK variant runs the production metal datacopy API, so only it needs the metal headers and the globals
// that API reads. Each one stands in for what the metal JIT build writes into the generated llk_operands.h
// (tt_metal/jit_build/genfiles.cpp: emit_unpack_data_formats, emit_unpack_tile_dims, emit_compute_scalar_descriptors);
// here they are filled from the runtime params. If the API reads another global, or an array changes size in
// production, mirror it here.
// DST_SYNC_MODE and DST_ACCUM_MODE: the scalar descriptors from emit_compute_scalar_descriptors.
constexpr auto DST_SYNC_MODE  = dest_sync;
constexpr bool DST_ACCUM_MODE = is_fp32_dest_acc_en;
// unpack_src_format and unpack_dst_format: emit_unpack_data_formats (one entry per operand here, a table over all buffers in production).
static std::uint32_t unpack_src_format[1];
static std::uint32_t unpack_dst_format[1];
// unpack_tile_num_faces, unpack_tile_face_r_dim, unpack_narrow_tile, unpack_num_faces_r_dim, unpack_num_faces_c_dim:
// emit_unpack_tile_dims.
static std::uint8_t unpack_tile_num_faces[1];
static std::uint8_t unpack_tile_face_r_dim[1];
static std::uint8_t unpack_narrow_tile[1];
static std::uint8_t unpack_num_faces_r_dim[1];
static std::uint8_t unpack_num_faces_c_dim[1];

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#include "llk_math_unary_datacopy_api.h"
#pragma GCC diagnostic pop
#endif // COPY_BLOCK_METAL_API

// Per-tile route, or with COPY_BLOCK the production llk_math_eltwise_unary_datacopy_block_route.
__attribute__((always_inline)) inline void datacopy_tiles(
    [[maybe_unused]] RUNTIME_PARAMETERS params, const std::uint32_t dst_index, [[maybe_unused]] const std::uint32_t ntiles)
{
#ifdef COPY_BLOCK_METAL_API
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces         = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM   = params.TEST_FACE_R_DIM;
    const std::uint32_t num_faces_r_dim_A = params.num_faces_r_dim_A;
    const std::uint32_t num_faces_c_dim_A = params.num_faces_c_dim_A;
#endif
    if constexpr (COPY_BLOCK)
    {
        unpack_src_format[0]      = formats.math;
        unpack_dst_format[0]      = formats.math;
        unpack_tile_num_faces[0]  = num_faces;
        unpack_tile_face_r_dim[0] = TEST_FACE_R_DIM;
        unpack_narrow_tile[0]     = 0;
        unpack_num_faces_r_dim[0] = num_faces_r_dim_A;
        unpack_num_faces_c_dim[0] = num_faces_c_dim_A;
        llk_math_eltwise_unary_datacopy_block_route<DATA_COPY_TYPE, is_fp32_dest_acc_en>(dst_index, ntiles, 0);
    }
    else
    {
        _llk_math_eltwise_unary_datacopy_(dst_index);
    }
#else
    _llk_math_eltwise_unary_datacopy_(dst_index);
#endif
}
#endif
