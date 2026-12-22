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

        // compute_kernel_hw_startup configures both unpackers; pack_untilize_init then inits a one-tile unpack.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        if constexpr (unpack_to_dest)
        {
            _llk_unpack_dest_init_();
            _llk_unpack_unary_operand_to_dest_init_(bfd_unpack, tensor_shape_A);
        }
        else
        {
            _llk_unpack_unary_operand_init_<SELECTED_UNPACKER, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, tensor_shape_A, 1 /*num_tiles*/);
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
        else if constexpr (unpack_to_dest)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    // Unpack one tile row at a time for double-buffering with packer (SyncHalf).
                    // Writing all tiles at once would cause pack's section done ZEROACC to wipe
                    // subsequent tile rows after packing the first one.
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    for (std::uint32_t block_ct = 0; block_ct < BLOCK_CT_DIM; block_ct++)
                    {
                        _llk_unpack_unary_operand_to_dest_tile_(block_rt * BLOCK_CT_DIM + block_ct /*l1_tile_idx*/, block_ct /*dst_tile_idx*/, tensor_shape_A);
                    }
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                // pack_untilize_block unpacks one tile at a time, row by row.
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    for (std::uint32_t block_ct = 0; block_ct < BLOCK_CT_DIM; block_ct++)
                    {
                        _llk_unpack_unary_operand_<SELECTED_UNPACKER>(block_rt * BLOCK_CT_DIM + block_ct /*l1_tile_idx*/, tensor_shape_A);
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
#ifndef SPEED_OF_LIGHT
    const std::uint32_t num_faces       = params.num_faces;
    const std::uint32_t TEST_FACE_R_DIM = params.TEST_FACE_R_DIM;
#endif
    // Every thread opens both zones even when it has no work here: the rendezvous waits for all four.
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (
        PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE ||
        (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE && unpack_to_dest))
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
            _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(
                num_faces * TEST_FACE_R_DIM /*num_rows_per_matrix*/, 1 /*num_matrices*/);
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
                constexpr std::uint32_t src_handshake_iters = LOOP_FACTOR * BLOCK_RT_DIM * BLOCK_CT_DIM;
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
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                    {
                        for (std::uint32_t block_ct = 0; block_ct < BLOCK_CT_DIM; block_ct++)
                        {
                            _llk_math_eltwise_unary_datacopy_(block_ct);
                        }
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                        // Stands in for the idle pack's release, so MATH_PACK never fills up.
                        ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                    }
                }
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                    {
                        _llk_math_wait_for_dest_available_();
                        for (std::uint32_t block_ct = 0; block_ct < BLOCK_CT_DIM; block_ct++)
                        {
                            _llk_math_eltwise_unary_datacopy_(block_ct);
                        }
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            // Math owns each Dest section and lends it to the unpack-to-dest copy.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    _llk_math_wait_for_dest_available_();
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    // Stands in for the idle pack's release, so MATH_PACK never fills up.
                    ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                }
            }
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Stand-in lender: unpack takes each section's DEST bank through the loan, as in production.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t block_rt = 0; block_rt < BLOCK_RT_DIM; block_rt++)
                {
                    _llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    // Pack is idle, so math takes MATH_PACK back.
                    ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);
                }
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

#ifdef PACK_TILE_SHAPE_COMPILE_TIME
// As production's get_output_tensor_shape: compile-time values, and each API call builds its own copy.
inline ckernel::TensorShape pack_tile_shape()
{
    return {PACK_TILE_FACE_R_DIM, PACK_TILE_FACE_C_DIM, PACK_TILE_NUM_FACES_R_DIM, PACK_TILE_NUM_FACES_C_DIM};
}

// Unpack and math read the shape from the test parameters, and perf runs check no results, so the two must agree.
#ifdef SPEED_OF_LIGHT
static_assert(
    ckernel::make_tensor_shape(PACK_TILE_FACE_R_DIM, PACK_TILE_FACE_C_DIM, PACK_TILE_NUM_FACES_R_DIM, PACK_TILE_NUM_FACES_C_DIM) ==
        ckernel::make_tensor_shape(TEST_FACE_R_DIM, TEST_FACE_C_DIM, num_faces_r_dim_A, num_faces_c_dim_A),
    "the pack tile shape must equal the tile shape the unpack and math threads read");
#endif
#endif

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res       = params.buffer_Res;
#endif
#ifndef PACK_TILE_SHAPE_COMPILE_TIME
    const ckernel::TensorShape tensor_shape = TENSOR_SHAPE_FROM_PARAMS(params);
#elif !defined(SPEED_OF_LIGHT)
    // A SPEED_OF_LIGHT build checks this at compile time. It runs before the INIT zone, so it is not timed.
    LLK_ASSERT(pack_tile_shape() == TENSOR_SHAPE_FROM_PARAMS(params), "the pack tile shape must equal the tile shape the unpack and math threads read");
#endif
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
    {
        _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
#ifdef PACK_TILE_SHAPE_COMPILE_TIME
        const ckernel::TensorShape tensor_shape = pack_tile_shape();
#endif
        // Match WH/BH PACK_ISOLATE: no math↔pack handshake;
        // pack from whatever is in dest.
        // Explicitly clear wait_mask — CFG can persist across run-types in the same session.
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            set_up_zero_dest_dvalid_handshake_for_pack();
        }

        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        if (_llk_pack_untilize_is_strided_(tensor_shape))
        {
            // PACR_STRIDE quirk: non-32x32 tiles index L1 rows as tiles, so the BD is built with y_dim = 1.
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0, ckernel::trisc::L1AccessMode::Strided>(
                tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        }
        else
        {
            ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0, ckernel::trisc::L1AccessMode::Continuous>(
                tensor_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        }

        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        _llk_pack_untilize_init_<FULL_CT_DIM, BLOCK_CT_DIM>(bfd_pack, tensor_shape);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
#ifdef PACK_TILE_SHAPE_COMPILE_TIME
        const ckernel::TensorShape tensor_shape = pack_tile_shape();
#endif
        // _llk_pack_untilize_ packs one block ct_dim of tiles (one tile row) at a time.
        const std::uint32_t y_stride_external = FULL_CT_DIM * tensor_shape.num_faces_r_dim * tensor_shape.face_r_dim;

        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t y = 0; y < BLOCK_RT_DIM; y++)
                {
                    // Each tile row is produced in alternating banks (SyncHalf).
                    // Read from dest_idx 0; section done zeroes the current bank
                    // and switches the packer to the other bank.
                    _llk_pack_untilize_<is_fp32_dest_acc_en>(0 /*dest_idx*/, y * y_stride_external /*l1_tile_idx*/, tensor_shape);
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
                for (std::uint32_t y = 0; y < BLOCK_RT_DIM; y++)
                {
                    _llk_packer_wait_for_math_done_();
                    _llk_pack_untilize_<is_fp32_dest_acc_en>(0 /*dest_idx*/, y * y_stride_external /*l1_tile_idx*/, tensor_shape);
                    _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
