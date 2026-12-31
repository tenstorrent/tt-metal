// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole-only unit test for the experimental SDPA custom matmul LLK
// (api/compute/experimental/sdpa_custom_mm.h -> sdpa_custom_mm_block, promoted by
// tt-metal #53295, item 3).
//
// This test replicates the body of ckernel::sdpa_custom_mm_block(...) call-for-call from
// the low-level LLKs, because a tt-llk test cannot include tt_metal/hw/inc/api/compute.
// The three threads mirror the compute API exactly:
//
//   UNPACK  llk_unpack_AB_custom_mm_init<transpose, false /* clear_src */>
//                                                      -> _llk_unpack_AB_custom_mm_init_
//           llk_unpack_AB_sdpa_custom_mm<read_transposed>
//                                                      -> _llk_unpack_AB_sdpa_custom_mm_
//   MATH    llk_math_sdpa_custom_mm_init<transpose>    -> _llk_math_sdpa_custom_mm_init_
//           llk_math_sdpa_custom_mm<signal_granularity>-> _llk_math_sdpa_custom_mm_
//   PACK    llk_pack_* + the sdpa_custom_mm_block_init_pack_short() Z/W-stride RMWs
//
// ---------------------------------------------------------------------------------------
// GOLDEN DERIVATION (mirrors llk_math_sdpa_custom_mm.h + the block() wrapper)
// ---------------------------------------------------------------------------------------
// sdpa_custom_mm is the SDPA QK^T / PV matmul. Operand mapping (from the unpack API,
// llk_unpack_AB_sdpa_custom_mm_api.h): operand0 (in0) -> SrcB, operand1 (in1) -> SrcA.
// In Tensix matmul the lhs is unpacked into SrcB and the rhs into SrcA, so:
//
//     out[M,N] = in0[M,K] @ in1[K,N]          (LoFi fidelity, the only mode this LLK supports)
//
// with the custom_mm layout limits (llk_unpack_AB_custom_mm.h):
//     in0 (SrcB) tile shape [M, 32], M in {1,2,4,8}   -> operandB_face_r_dim
//     in1 (SrcA) tile shape [32, 32]
//     rt_dim = 1, ct_dim = N/32 in [1,16], kt_dim = K/32 >= 1
//
// _llk_math_sdpa_custom_mm_ does exactly one accumulating MVMUL walk:
//   - _llk_math_sdpa_custom_mm_mask_dest_ first ZEROes the ct_dim result tiles in DEST
//     (mask_chunk=false path: TT_ZEROACC per tile). mask_chunk=true would instead unpack a
//     mask tile into SrcB and MOVB2D-broadcast it. SDPA_MASK_REENTRY tests this with a
//     host-provided mask, followed by an unmasked pass. With mask_chunk=false DEST starts
//     at zero, so the result is the plain accumulated product below.
//   - It then runs the kt-deep MVMUL walk (one iteration per k-tile),
//     accumulating in0[:, k] * in1[k, :] over all k into the ct_dim output tiles.
//   - The FPU->SFPU semaphore posts (signal_granularity cadence) are pure signalling to a
//     downstream SFPU consumer; they do NOT change the numeric result. PACK drains
//     these notifications after waiting for the completed matmul.
//
// So the golden is the standard LoFi tiled matmul A@B, computed on the host with
// MatmulGolden (LoFi), and only the M defined output rows per tile are validated -- the
// remaining 32-M rows of each output tile are undefined padding (in0 only has M rows).
//
// signal_granularity == ct_dim takes the single-post fast path in the header; the numeric
// result is identical, so it is a compile-only variant here.

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// Globals required by the test framework.
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// SIGNAL_GRANULARITY is emitted by the SDPA_SIGNAL_GRANULARITY template param.
// READ_TRANSPOSED / MM_TRANSPOSE are emitted by SDPA_CUSTOM_MM_FLAGS.
#ifndef SIGNAL_GRANULARITY
#define SIGNAL_GRANULARITY 1
#endif
#ifndef READ_TRANSPOSED
#define READ_TRANSPOSED false
#endif
#ifndef MM_TRANSPOSE
#define MM_TRANSPOSE false
#endif

#ifndef SDPA_MASK_REENTRY
#define SDPA_MASK_REENTRY false
#endif
#ifndef SDPA_INPUT_TILE_OFFSET
#define SDPA_INPUT_TILE_OFFSET 0
#endif
#ifndef SDPA_PRESERVE_SRC_ZERO_FLAG
#define SDPA_PRESERVE_SRC_ZERO_FLAG false
#endif
constexpr std::uint32_t SDPA_PASSES = SDPA_MASK_REENTRY ? 2 : 1;
#ifdef SDPA_ROW_STRIDE
constexpr std::uint32_t SDPA_INPUT_ROW_STRIDE = READ_TRANSPOSED && SDPA_ROW_STRIDE != 0 ? SDPA_ROW_STRIDE : KT_DIM;
#else
constexpr std::uint32_t SDPA_INPUT_ROW_STRIDE = KT_DIM;
#endif
constexpr std::uint32_t SDPA_MASK_TILE_INDEX = SDPA_INPUT_TILE_OFFSET + SDPA_INPUT_ROW_STRIDE * CT_DIM;

#ifdef LLK_TRISC_UNPACK

#include "experimental/llk_unpack_AB_sdpa_custom_mm.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t in0_face_r_dim     = params.in0_face_r_dim;
    const std::uint32_t in1_face_r_dim     = params.in1_face_r_dim;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;
    const auto& buffer_A                   = params.buffer_A;
    const auto& buffer_B                   = params.buffer_B;
#endif

    {
        START_PERF_MEASURE("INIT")
        // in1 -> SrcA (rhs, [32,32] tiles), in0 -> SrcB (lhs, [M,32] narrow tiles).
        // _llk_unpack_hw_configure_ takes (unpA, unpB) pairs; unpA = SrcA = in1, unpB = SrcB = in0.
        // Both inputs are Float16_b, so the src/dst formats are identical either way; the face
        // geometry is what differs (in1: 16-row faces x4, in0: M-row faces x2).
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src, // unpA_src : in1 (SrcA)
            formats.unpack_B_src, // unpB_src : in0 (SrcB)
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            ckernel::make_tensor_shape_from_legacy(in1_face_r_dim, num_faces_A), // unpA: in1, 16-row faces x4
            ckernel::make_tensor_shape_from_legacy(in0_face_r_dim, num_faces_B), // unpB: in0, M-row faces x2
            TILE_SIZE_UNPACK_A,                                                  // unpA_tile_size: in1 [32,32]
            TILE_SIZE_UNPACK_B);                                                 // unpB_tile_size: in0 [M,32]

        // init: unpB_face_r_dim = in0 row count (M), unpA_dst_format selects the profiling
        // heuristic (post1) in the MOP config.
        _llk_unpack_AB_custom_mm_init_<MM_TRANSPOSE, false /* clear_src */>(in0_face_r_dim, formats.unpack_A_dst, CT_DIM);
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Mirror custom_mm's interleaved SrcA/SrcB MOP; bulk posting can fill SrcA before math sees SrcB.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t pass = 0; pass < SDPA_PASSES; ++pass)
                {
                    if (SDPA_MASK_REENTRY && pass == 0)
                    {
                        _perf_unpack_stream_set_valid<false, true, PERF_RUN_TYPE>(1);
                    }
                    for (std::uint32_t k = 0; k < KT_DIM; ++k)
                    {
                        _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
                        if constexpr (CT_DIM > 1)
                        {
                            _perf_unpack_stream_set_valid<true, false, PERF_RUN_TYPE>(CT_DIM - 1);
                        }
                    }
                }
            }
        }
        else
        {
            // L1 size of one in0 k-tile: two dense [M, 16] faces in in0's format, in 16-byte words
            const std::uint32_t in0_k_tile_size = SCALE_DATUM_SIZE(formats.unpack_B_src, 2 * in0_face_r_dim * FACE_C_DIM) >> 4;
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                // Run: base_address_a = in1 (SrcA), base_address_b = in0 (SrcB).
                // The re-entry variant appends a mask to in1 and uses it only on the first pass.
                // Each call covers the whole kt walk, split into SrcB face walks above CUSTOM_MM_MAX_KT_PER_WALK k-tiles.
                for (std::uint32_t pass = 0; pass < SDPA_PASSES; ++pass)
                {
                    _llk_unpack_AB_sdpa_custom_mm_<READ_TRANSPOSED, SDPA_MASK_REENTRY>(
                        L1_ADDRESS(buffer_A[0]),                                            // base_address_a : in1 (SrcA, rhs)
                        L1_ADDRESS(buffer_B[0]),                                            // base_address_b : in0 (SrcB, lhs)
                        SDPA_MASK_REENTRY ? L1_ADDRESS(buffer_A[SDPA_MASK_TILE_INDEX]) : 0, // base_address_mask
                        SDPA_INPUT_TILE_OFFSET,                                             // tile_index_a
                        0,                                                                  // tile_index_b
                        TILE_SIZE_UNPACK_A,                                                 // tile_size_a (in1 [32,32])
                        in0_k_tile_size,                                                    // tile_size_b (in0 [M,32])
                        KT_DIM,
                        CT_DIM,
                        SDPA_MASK_REENTRY && pass == 0, // mask_chunk: first pass only
                        in0_face_r_dim                  // operandB_face_r_dim : in0 row count (M)
#ifdef SDPA_ROW_STRIDE
                        ,
                        SDPA_ROW_STRIDE
#endif
                    );
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

// NOTE: llk_math_sdpa_custom_mm.h's _llk_math_sdpa_custom_mm_ declares
// `operandB_face_r_dim` but never reads it in either the fast (signal_granularity == ct_dim)
// or the general MOP/MVMUL path, so every instantiation trips -Werror=unused-parameter. This
// is a compile-level inconsistency with the canonical LLK header conventions (the param would
// be [[maybe_unused]] or dropped there), not a functional defect. We cannot edit the promoted
// header from a test, so we locally suppress the diagnostic across its include. The operand-B
// row count is still supplied via the runtime arg.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include "experimental/llk_math_sdpa_custom_mm.h"
#pragma GCC diagnostic pop
#include "llk_math_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_face_r_dim = params.in0_face_r_dim;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        // FPU_SFPU keeps whatever Value and Max the previous kernel on the core left; restore the reset state.
        t6_semaphore_init(semaphore::FPU_SFPU, 0 /* min_value */, semaphore::SEMAPHORE_MAX_VALUE /* max_value */);

        if constexpr (SDPA_PRESERVE_SRC_ZERO_FLAG)
        {
            // Leave the Src zero flag at keep, as a preceding copy_init does. The init must restore the
            // operand-driven value, or MVMUL keeps the denormal SrcB operands it should flush.
            math::_configure_preserve_zero_flag_state_();
        }

        // init: operandB_face_r_dim = in0 row count (M), ct_dim programs the MVMUL template.
        _llk_math_sdpa_custom_mm_init_<MM_TRANSPOSE>(in0_face_r_dim, CT_DIM);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Mask chunk clears SrcB, then each K clears SrcA (CT_DIM-1) and SrcA+SrcB.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t pass = 0; pass < SDPA_PASSES; ++pass)
                {
                    if (SDPA_MASK_REENTRY && pass == 0)
                    {
                        _perf_math_stream_clear_valid<false, true, PERF_RUN_TYPE>(1);
                    }
                    for (std::uint32_t k = 0; k < KT_DIM; ++k)
                    {
                        if constexpr (CT_DIM > 1)
                        {
                            _perf_math_stream_clear_valid<true, false, PERF_RUN_TYPE>(CT_DIM - 1);
                        }
                        _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t pass = 0; pass < SDPA_PASSES; ++pass)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
                    }
                    // Seed DEST from the mask on the first re-entry pass, otherwise zero it,
                    // then accumulate the whole kt walk into ct_dim tiles.
                    _llk_math_sdpa_custom_mm_<SIGNAL_GRANULARITY>(
                        in0_face_r_dim, 0 /* dst_index */, KT_DIM, CT_DIM, SDPA_MASK_REENTRY && pass == 0 /* mask_chunk */);
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

using namespace ckernel;

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_PACK = params.TILE_SIZE_PACK;
    const std::uint32_t in0_face_r_dim = params.in0_face_r_dim;
    const std::uint32_t num_faces      = params.num_faces;
    const auto& buffer_Res             = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        // Mirror sdpa_custom_mm_block_init's PACK branch: standard pack hw_configure/init/dest
        // for [M,32] tiles, then the sdpa_custom_mm_block_init_pack_short() Z/W-stride RMWs that
        // pack the ct_dim result tiles densely (two half-tile faces per output).
        _llk_pack_dest_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src, formats.pack_dst, TILE_SIZE_PACK, ckernel::make_tensor_shape_from_legacy(in0_face_r_dim, num_faces), true /* partial_face */);

        _llk_pack_init_<PackMode::Default, false /* zero_output */, false /* skip_addrmod_config */, true /* skip_packer_strides */>(
            formats.pack_src, in0_face_r_dim, TILE_C_DIM, num_faces, 1 /* num_tiles */, false /* skip_bh_tilize_workaround */);

        // sdpa_custom_mm_block_init_pack_short(): Z-stride = FACE_C_DIM * 8 * 2,
        // W-stride = (TILE_NUM_FACES / 2) * FACE_C_DIM * 8 * 2. Both are spelled here exactly
        // as the compute API spells them.
        cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Zstride_RMW>(FACE_C_DIM * 8 * 2);
        cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>((TILE_NUM_FACES / 2) * FACE_C_DIM * 8 * 2);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Drain math's FPU->SFPU notifications so the 4-bit semaphore cannot saturate.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t pass = 0; pass < SDPA_PASSES; ++pass)
                {
                    for (std::uint32_t signal = 0; signal < CT_DIM / SIGNAL_GRANULARITY; ++signal)
                    {
                        t6_semaphore_wait_on_zero<p_stall::STALL_PACK>(semaphore::FPU_SFPU);
                        t6_semaphore_get<p_stall::PACK>(semaphore::FPU_SFPU);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t pass = 0; pass < SDPA_PASSES; ++pass)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_packer_wait_for_math_done_();
                        // Consume the FPU->SFPU notifications so subsequent passes cannot
                        // overflow the 4-bit semaphore. PACK is the consumer in fused SDPA.
                        for (std::uint32_t signal = 0; signal < CT_DIM / SIGNAL_GRANULARITY; ++signal)
                        {
                            t6_semaphore_get<p_stall::PACK>(semaphore::FPU_SFPU);
                        }
                    }
                    for (std::uint32_t i = 0; i < CT_DIM; ++i)
                    {
                        _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(i, L1_ADDRESS(buffer_Res[pass * CT_DIM + i]));
                    }
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    // sdpa_custom_mm_block_uninit(): restore the default tile Z/W strides.
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Zstride_RMW>(FACE_C_DIM * FACE_R_DIM * 2);
    cfg_reg_rmw_tensix<PCK0_ADDR_CTRL_ZW_REG_0_Wstride_RMW>(TILE_NUM_FACES * FACE_C_DIM * FACE_R_DIM * 2);
}

#endif
