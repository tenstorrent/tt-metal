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

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_unpack_matmul.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const std::uint32_t REPEAT_BLOCKS = params.NUM_BLOCKS;
    const Operand& buffer_A           = params.buffer_A;
    const Operand& buffer_B           = params.buffer_B;
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);
    const ckernel::TensorShape tensor_shape_B =
        ckernel::make_tensor_shape(params.in1_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_B, params.num_faces_c_dim_B);
#else
    constexpr std::uint32_t REPEAT_BLOCKS         = NUM_BLOCKS;
    constexpr ckernel::TensorShape tensor_shape_A = ckernel::make_tensor_shape(in0_face_r_dim, in0_face_c_dim, num_faces_r_dim_A, num_faces_c_dim_A);
    constexpr ckernel::TensorShape tensor_shape_B = ckernel::make_tensor_shape(in1_face_r_dim, in1_face_c_dim, num_faces_r_dim_B, num_faces_c_dim_B);
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block    = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t dest_blocks = RT_DIM / rt_block;
    // MATMUL_TILE_MODE unpacks one A tile and one B tile per call, as the per-tile matmul_tiles path does.
    const std::uint32_t call_ct_dim = MATMUL_TILE_MODE ? 1 : CT_DIM;
    const std::uint32_t call_rt_dim = MATMUL_TILE_MODE ? 1 : rt_block;
    // Streamed-operand tile grouping (shared with production llk_api); both threads must agree on it.
    const std::uint8_t tile_group = ckernel::trisc::matmul_effective_tile_group_<static_cast<ckernel::MathFidelity>(MATH_FIDELITY)>(
        CT_DIM, rt_block, tensor_shape_A, tensor_shape_B, ENABLE_DIRECT_INDEXING || ENABLE_2X_FORMAT || UNPACK_TRANSPOSE_FACES || MATMUL_TILE_MODE);

    {
        START_PERF_MEASURE("INIT")
        // Matmul flips the unpacker roles: _llk_unpack_matmul_init_ arg0 drives UNPACR1/SrcB, arg1 drives
        // UNPACR0/SrcA -- so operand A is recorded under Unp1 and operand B under Unp0 (matches product).
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(tensor_shape_A, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(tensor_shape_B, L1_ADDRESS(buffer_B[0]), formats.unpack_B_src);
        constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;
        _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_B>(static_cast<DataFormat>(formats.unpack_A_dst));
        _llk_unpack_hw_configure_<ckernel::p_unpacr::UNP_A>(static_cast<DataFormat>(formats.unpack_B_dst));

        _llk_unpack_matmul_init_<UNPACK_TRANSPOSE_FACES>(bfd_a, bfd_b, call_ct_dim, call_rt_dim, KT_DIM, tensor_shape_A, tensor_shape_B, tile_group);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            const std::uint32_t calls = MATMUL_TILE_MODE ? rt_block * CT_DIM : 1;
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(
                LOOP_FACTOR * REPEAT_BLOCKS * dest_blocks * calls, call_rt_dim, KT_DIM, call_ct_dim, 1 /*num_blocks*/, tile_group);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                // Each block is the next rt_block rows of A; B is shared by every block.
                for (std::uint32_t repeat = 0; repeat < REPEAT_BLOCKS; repeat++)
                {
                    for (std::uint32_t block = 0; block < dest_blocks; block++)
                    {
                        for (std::uint32_t j = 0; j < KT_DIM; j++)
                        {
                            if constexpr (MATMUL_TILE_MODE)
                            {
                                for (std::uint32_t r = 0; r < rt_block; r++)
                                {
                                    for (std::uint32_t c = 0; c < CT_DIM; c++)
                                    {
                                        _llk_unpack_matmul_(
                                            call_ct_dim,
                                            call_rt_dim,
                                            KT_DIM,
                                            (block * rt_block + r) * KT_DIM + j,
                                            j * CT_DIM + c,
                                            tensor_shape_A,
                                            tensor_shape_B);
                                    }
                                }
                            }
                            else
                            {
                                _llk_unpack_matmul_(CT_DIM, rt_block, KT_DIM, block * rt_block * KT_DIM + j, j * CT_DIM, tensor_shape_A, tensor_shape_B);
                            }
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

#include "llk_math_common.h"
#include "llk_math_matmul.h"
#include "params.h"

// The test sweeps tile mode with the standard MOP only; the direct-indexing and 2x inits stay on the block path here.
static_assert(!MATMUL_TILE_MODE || (!ENABLE_DIRECT_INDEXING && !ENABLE_2X_FORMAT), "MATMUL_TILE_MODE runs the standard MOP only");

// One K step into the rt_dim x ct_dim block of output tiles, Dest index r * ct_dim + c.
template <bool SET_DEST_BASE = true>
inline void matmul_kt_step(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    if constexpr (MATMUL_TILE_MODE)
    {
        for (std::uint32_t r = 0; r < rt_dim; r++)
        {
            for (std::uint32_t c = 0; c < ct_dim; c++)
            {
                _llk_math_matmul_tile_(r * ct_dim + c);
            }
        }
    }
    else
    {
        _llk_math_matmul_block_<SET_DEST_BASE>(ct_dim, rt_dim);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const std::uint32_t REPEAT_BLOCKS = params.NUM_BLOCKS;
    const ckernel::TensorShape tensor_shape_A =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in0_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_A);
    const ckernel::TensorShape tensor_shape_B =
        ckernel::make_tensor_shape(params.in1_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_B, params.num_faces_c_dim_B);
#else
    constexpr std::uint32_t REPEAT_BLOCKS         = NUM_BLOCKS;
    constexpr ckernel::TensorShape tensor_shape_A = ckernel::make_tensor_shape(in0_face_r_dim, in0_face_c_dim, num_faces_r_dim_A, num_faces_c_dim_A);
    constexpr ckernel::TensorShape tensor_shape_B = ckernel::make_tensor_shape(in1_face_r_dim, in1_face_c_dim, num_faces_r_dim_B, num_faces_c_dim_B);
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block    = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t dest_blocks = RT_DIM / rt_block;
    // MATMUL_TILE_MODE configures a 1x1 block and writes each output tile at its own Dest index.
    const std::uint32_t call_ct_dim = MATMUL_TILE_MODE ? 1 : CT_DIM;
    const std::uint32_t call_rt_dim = MATMUL_TILE_MODE ? 1 : rt_block;
    // Streamed-operand tile grouping (shared with production llk_api); both threads must agree on it.
    const std::uint8_t tile_group = ckernel::trisc::matmul_effective_tile_group_<static_cast<ckernel::MathFidelity>(MATH_FIDELITY)>(
        CT_DIM, rt_block, tensor_shape_A, tensor_shape_B, ENABLE_DIRECT_INDEXING || ENABLE_2X_FORMAT || UNPACK_TRANSPOSE_FACES || MATMUL_TILE_MODE);
    // compute_kernel_hw_startup work: production runs it before the op's init, so it stays out of INIT.
    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
    {
        _llk_math_pack_sync_init_<dest_sync>();
    }
    {
        START_PERF_MEASURE("INIT")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Math isolate keeps the FPU→PACK dest-dvalid producer setup.
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }

        DataFormat math_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);

        // ENABLE_2X_FORMAT enables the 2x-packed FP4 matmul path (8 MVMULs per tile vs 16, K-dim
        // halved per MVMUL via the SrcA 2x sub-datum expansion). Set when SrcA/SrcB are
        // configured as MxFp4_2x_A or MxFp4_2x_B.
        // ENABLE_DIRECT_INDEXING selects the DI variant (MVMULDI with explicit indices) vs
        // the auto-increment-addr_mod MVMUL variant.
        _llk_math_matmul_init_<(ckernel::MathFidelity)MATH_FIDELITY, ENABLE_DIRECT_INDEXING, ENABLE_2X_FORMAT>(
            static_cast<DataFormat>(formats.math), static_cast<DataFormat>(formats.math), call_ct_dim, call_rt_dim, tensor_shape_A, tensor_shape_B, tile_group);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            const std::uint32_t calls = MATMUL_TILE_MODE ? rt_block * CT_DIM : 1;
            _perf_math_matmul_mock<PERF_RUN_TYPE>(
                LOOP_FACTOR * REPEAT_BLOCKS * dest_blocks * calls, call_rt_dim, KT_DIM, call_ct_dim, 1 /*num_blocks*/, tile_group);
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR * REPEAT_BLOCKS * dest_blocks; loop++)
            {
                _llk_math_matmul_set_dest_base_();
                // tile_group == 1 (32x32 tiles) keeps the literal-1 call so the grouping math folds away.
                if (tile_group == 1)
                {
                    for (std::uint32_t i = 0; i < KT_DIM; i++)
                    {
                        matmul_kt_step<false /*SET_DEST_BASE*/>(CT_DIM, rt_block);
                    }
                }
                else
                {
                    for (std::uint32_t i = 0; i < KT_DIM; i++)
                    {
                        _llk_math_matmul_block_<false /*SET_DEST_BASE*/>(CT_DIM, rt_block, tile_group);
                    }
                }
            }
        }
        else
        {
            // One Dest section per block of rt_block x CT_DIM output tiles.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR * REPEAT_BLOCKS * dest_blocks; loop++)
            {
                _llk_math_wait_for_dest_available_();
                _llk_math_matmul_set_dest_base_();
                // tile_group == 1 (32x32 tiles) keeps the literal-1 call so the grouping math folds away.
                if (tile_group == 1)
                {
                    for (std::uint32_t i = 0; i < KT_DIM; i++)
                    {
                        matmul_kt_step<false /*SET_DEST_BASE*/>(CT_DIM, rt_block);
                    }
                }
                else
                {
                    for (std::uint32_t i = 0; i < KT_DIM; i++)
                    {
                        _llk_math_matmul_block_<false /*SET_DEST_BASE*/>(CT_DIM, rt_block, tile_group);
                    }
                }
                _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_matmul.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t REPEAT_BLOCKS = params.NUM_BLOCKS;
    const Operand& buffer_Res         = params.buffer_Res;
    const ckernel::TensorShape output_shape =
        ckernel::make_tensor_shape(params.in0_face_r_dim, params.in1_face_c_dim, params.num_faces_r_dim_A, params.num_faces_c_dim_B);
#else
    constexpr std::uint32_t REPEAT_BLOCKS       = NUM_BLOCKS;
    constexpr ckernel::TensorShape output_shape = ckernel::make_tensor_shape(in0_face_r_dim, in1_face_c_dim, num_faces_r_dim_A, num_faces_c_dim_B);
#endif
    // An output taller than one Dest section runs as blocks of rt_block rows, one section each.
    const std::uint32_t rt_block    = matmul_rows_per_dest_section<dest_sync, is_fp32_dest_acc_en>(RT_DIM, CT_DIM);
    const std::uint32_t dest_blocks = RT_DIM / rt_block;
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

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(output_shape, L1_ADDRESS(buffer_Res[0]), formats.pack_dst);
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(static_cast<DataFormat>(formats.pack_src), ckernel::ReluConfig::none());
        if constexpr (PERF_RUN_TYPE != PerfRunType::L1_TO_L1)
        {
            _llk_pack_dest_init_<p_pacr::PACK0, dest_sync>();
        }
        _llk_pack_matmul_init_(bfd_pack, rt_block, CT_DIM, 1 /*num_subblocks_c_dim*/, output_shape);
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
                for (std::uint32_t repeat = 0; repeat < REPEAT_BLOCKS; repeat++)
                {
                    for (std::uint32_t block = 0; block < dest_blocks; block++)
                    {
                        _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, (repeat * RT_DIM + block * rt_block) * CT_DIM /*start_l1_tile_idx*/, output_shape);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t repeat = 0; repeat < REPEAT_BLOCKS; repeat++)
                {
                    for (std::uint32_t block = 0; block < dest_blocks; block++)
                    {
                        _llk_packer_wait_for_math_done_();
                        _llk_pack_matmul_(0 /*start_math_dest_tile_idx*/, (repeat * RT_DIM + block * rt_block) * CT_DIM /*start_l1_tile_idx*/, output_shape);
                        _llk_pack_dest_semaphore_section_done_<p_pacr::PACK0, dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
