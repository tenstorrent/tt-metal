// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Dedicated functional and perf test kernel for Blackhole specialized matmul LLKs:
//   - MATMUL_SPEC_MODE == 1: Dedicated 1x1 (_llk_unpack_AB_matmul_1x1_ + _llk_math_matmul_1x1_)
//   - MATMUL_SPEC_MODE == 2: Compile-time MatmulConfig block primitives (Phase 2)
//   - MATMUL_SPEC_MODE == 3: Fused multi-k-step unpack (_llk_unpack_AB_matmul_k_) (Phase 3)

#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

#ifndef MATMUL_SPEC_MODE
#define MATMUL_SPEC_MODE 1
#endif

#ifndef SPEC_CT_DIM
#define SPEC_CT_DIM 1
#endif
#ifndef SPEC_RT_DIM
#define SPEC_RT_DIM 1
#endif
#ifndef SPEC_KT_DIM
#define SPEC_KT_DIM 0
#endif
#ifndef SPEC_ROW_MOP
#define SPEC_ROW_MOP false
#endif
#ifndef SPEC_K_GT_1
#define SPEC_K_GT_1 false
#endif
#ifndef SPEC_IN0_FMT
#define SPEC_IN0_FMT DataFormat::Invalid
#endif
#ifndef SPEC_IN1_FMT
#define SPEC_IN1_FMT DataFormat::Invalid
#endif
#ifndef SPEC_DST_FMT
#define SPEC_DST_FMT DataFormat::Invalid
#endif

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;

    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
    const Operand& buffer_A    = params.buffer_A;
    const Operand& buffer_B    = params.buffer_B;
#endif

    constexpr ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    constexpr ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);
    [[maybe_unused]] constexpr int partial_face_a   = ckernel::matmul_unpack_face_by_face(in1_tensor_shape) ? 1 : 0;
    [[maybe_unused]] constexpr int partial_face_b   = ckernel::matmul_unpack_face_by_face(in0_tensor_shape) ? 1 : 0;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            in1_tensor_shape,
            in0_tensor_shape,
            TILE_SIZE_UNPACK_B,
            TILE_SIZE_UNPACK_B); // both buffers use full 32x32 L1 slots in test stimuli (TILE_SIZE_UNPACK_A is scaled for tiny in0)
#if MATMUL_SPEC_MODE == 1
        _llk_unpack_AB_matmul_1x1_init_<partial_face_a, partial_face_b>(UNPACK_TRANSPOSE_FACES, in0_tensor_shape, in1_tensor_shape);
#elif MATMUL_SPEC_MODE == 2 || MATMUL_SPEC_MODE == 3 || MATMUL_SPEC_MODE == 5
        constexpr ckernel::MatmulConfig spec_cfg {
            .ct_dim    = SPEC_CT_DIM,
            .rt_dim    = SPEC_RT_DIM,
            .kt_dim    = SPEC_KT_DIM,
            .fidelity  = MATH_FIDELITY,
            .dst_sync  = dest_sync,
            .throttle  = THROTTLE_LEVEL,
            .row_mop   = SPEC_ROW_MOP,
            .k_gt_1    = SPEC_K_GT_1,
            .transpose = UNPACK_TRANSPOSE_FACES != 0,
            .in0_shape = in0_tensor_shape,
            .in1_shape = in1_tensor_shape,
            .in0_fmt   = SPEC_IN0_FMT,
            .in1_fmt   = SPEC_IN1_FMT,
            .dst_fmt   = SPEC_DST_FMT,
        };
        _llk_unpack_AB_matmul_block_init_<spec_cfg>(UNPACK_TRANSPOSE_FACES, KT_DIM, in0_tensor_shape, in1_tensor_shape);
#if MATMUL_SPEC_MODE == 5
        // Exercise lightweight unpack re-arm path before TILE_LOOP (matches SDPA mm_no_mop_reinit_short).
        constexpr bool is_full_32x32 =
            (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM);
        _llk_unpack_AB_matmul_reinit_<0, 0, dest_sync, is_full_32x32>(
            UNPACK_TRANSPOSE_FACES, SPEC_CT_DIM, SPEC_RT_DIM, KT_DIM, in0_tensor_shape, in1_tensor_shape);
#endif
#elif MATMUL_SPEC_MODE == 4
        _llk_unpack_AB_matmul_init_<0, 0, dest_sync>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, in0_tensor_shape, in1_tensor_shape);
#endif
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS);
        }
        else
        {
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_A[RT_DIM * KT_DIM - 1])), "unpack A buffer top address is outside L1");
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_B[KT_DIM * CT_DIM - 1])), "unpack B buffer top address is outside L1");
            const std::uint32_t addr_a = L1_ADDRESS(buffer_A[0]);
            const std::uint32_t addr_b = L1_ADDRESS(buffer_B[0]);
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
#if MATMUL_SPEC_MODE == 1
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_unpack_AB_matmul_1x1_<0, 0, partial_face_a, partial_face_b>(
                            addr_a, addr_b, j /*tile_index_a*/, j /*tile_index_b*/, TILE_SIZE_UNPACK_B, TILE_SIZE_UNPACK_B, in0_tensor_shape, in1_tensor_shape);
                    }
#elif MATMUL_SPEC_MODE == 2
                    constexpr ckernel::MatmulConfig spec_cfg {
                        .ct_dim    = SPEC_CT_DIM,
                        .rt_dim    = SPEC_RT_DIM,
                        .kt_dim    = SPEC_KT_DIM,
                        .fidelity  = MATH_FIDELITY,
                        .dst_sync  = dest_sync,
                        .throttle  = THROTTLE_LEVEL,
                        .row_mop   = SPEC_ROW_MOP,
                        .k_gt_1    = SPEC_K_GT_1,
                        .transpose = UNPACK_TRANSPOSE_FACES != 0,
                        .in0_shape = in0_tensor_shape,
                        .in1_shape = in1_tensor_shape,
                        .in0_fmt   = SPEC_IN0_FMT,
                        .in1_fmt   = SPEC_IN1_FMT,
                        .dst_fmt   = SPEC_DST_FMT,
                    };
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_unpack_AB_matmul_block_<spec_cfg>(
                            addr_a,
                            addr_b,
                            j /*tile_index_a*/,
                            j * SPEC_CT_DIM /*tile_index_b*/,
                            TILE_SIZE_UNPACK_B,
                            TILE_SIZE_UNPACK_B,
                            KT_DIM,
                            in0_tensor_shape,
                            in1_tensor_shape);
                    }
#elif MATMUL_SPEC_MODE == 3 || MATMUL_SPEC_MODE == 5
                    constexpr ckernel::MatmulConfig spec_cfg {
                        .ct_dim    = SPEC_CT_DIM,
                        .rt_dim    = SPEC_RT_DIM,
                        .kt_dim    = SPEC_KT_DIM,
                        .fidelity  = MATH_FIDELITY,
                        .dst_sync  = dest_sync,
                        .throttle  = THROTTLE_LEVEL,
                        .row_mop   = SPEC_ROW_MOP,
                        .k_gt_1    = SPEC_K_GT_1,
                        .transpose = UNPACK_TRANSPOSE_FACES != 0,
                        .in0_shape = in0_tensor_shape,
                        .in1_shape = in1_tensor_shape,
                        .in0_fmt   = SPEC_IN0_FMT,
                        .in1_fmt   = SPEC_IN1_FMT,
                        .dst_fmt   = SPEC_DST_FMT,
                    };
                    _llk_unpack_AB_matmul_block_k_<spec_cfg>(
                        addr_a,
                        addr_b,
                        0 /*tile_index_a*/,
                        0 /*tile_index_b*/,
                        TILE_SIZE_UNPACK_B,
                        TILE_SIZE_UNPACK_B,
                        KT_DIM /*k_steps*/,
                        SPEC_CT_DIM /*in1_k_stride*/,
                        1 /*in0_k_stride*/,
                        KT_DIM,
                        in0_tensor_shape,
                        in1_tensor_shape);
#elif MATMUL_SPEC_MODE == 4
                    _llk_unpack_AB_matmul_k_<0, 0, dest_sync>(
                        addr_a,
                        addr_b,
                        0 /*tile_index_a*/,
                        0 /*tile_index_b*/,
                        TILE_SIZE_UNPACK_B,
                        TILE_SIZE_UNPACK_B,
                        in0_tensor_shape,
                        in1_tensor_shape,
                        CT_DIM,
                        RT_DIM,
                        KT_DIM,
                        KT_DIM /*k_steps*/,
                        CT_DIM /*in1_k_stride*/,
                        1 /*in0_k_stride*/);
#endif
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_matmul_custom_no_mop.h"
#include "llk_math_common.h"
#include "llk_math_matmul.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const std::uint32_t CT_DIM             = params.CT_DIM;
    const std::uint32_t RT_DIM             = params.RT_DIM;
    const std::uint32_t KT_DIM             = params.KT_DIM;
#endif

    constexpr ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    constexpr ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
#if MATMUL_SPEC_MODE == 1
        _llk_math_matmul_1x1_init_<MATH_FIDELITY, THROTTLE_LEVEL>(in0_tensor_shape, in1_tensor_shape, UNPACK_TRANSPOSE_FACES);
#elif MATMUL_SPEC_MODE == 2 || MATMUL_SPEC_MODE == 3
        constexpr ckernel::MatmulConfig spec_cfg {
            .ct_dim    = SPEC_CT_DIM,
            .rt_dim    = SPEC_RT_DIM,
            .kt_dim    = SPEC_KT_DIM,
            .fidelity  = MATH_FIDELITY,
            .dst_sync  = dest_sync,
            .throttle  = THROTTLE_LEVEL,
            .row_mop   = SPEC_ROW_MOP,
            .k_gt_1    = SPEC_K_GT_1,
            .transpose = UNPACK_TRANSPOSE_FACES != 0,
            .in0_shape = in0_tensor_shape,
            .in1_shape = in1_tensor_shape,
            .in0_fmt   = SPEC_IN0_FMT,
            .in1_fmt   = SPEC_IN1_FMT,
            .dst_fmt   = SPEC_DST_FMT,
        };
        _llk_math_matmul_block_init_<spec_cfg>(UNPACK_TRANSPOSE_FACES, in0_tensor_shape, in1_tensor_shape);
#elif MATMUL_SPEC_MODE == 4
        _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, false, dest_sync>(in0_tensor_shape, in1_tensor_shape, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
#elif MATMUL_SPEC_MODE == 5
        constexpr ckernel::MatmulConfig spec_cfg {
            .ct_dim    = SPEC_CT_DIM,
            .rt_dim    = SPEC_RT_DIM,
            .kt_dim    = SPEC_KT_DIM,
            .fidelity  = MATH_FIDELITY,
            .dst_sync  = dest_sync,
            .throttle  = THROTTLE_LEVEL,
            .row_mop   = false,
            .k_gt_1    = SPEC_K_GT_1,
            .transpose = UNPACK_TRANSPOSE_FACES != 0,
            .in0_shape = in0_tensor_shape,
            .in1_shape = in1_tensor_shape,
            .in0_fmt   = SPEC_IN0_FMT,
            .in1_fmt   = SPEC_IN1_FMT,
            .dst_fmt   = SPEC_DST_FMT,
        };
        _llk_math_matmul_init_no_mop_static_<spec_cfg>(UNPACK_TRANSPOSE_FACES);
        _llk_math_matmul_reinit_no_mop_static_<spec_cfg>(UNPACK_TRANSPOSE_FACES);
#endif
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS);
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    if constexpr (PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                    }
                    LLK_ASSERT(
                        (NUM_TILES_IN_BLOCK <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                        "Matmul block exceeds destination capacity");
#if MATMUL_SPEC_MODE == 1
                    _llk_math_matmul_1x1_<MATH_FIDELITY, THROTTLE_LEVEL>(DST_INDEX, KT_DIM);
#elif MATMUL_SPEC_MODE == 2 || MATMUL_SPEC_MODE == 3
                    constexpr ckernel::MatmulConfig spec_cfg {
                        .ct_dim    = SPEC_CT_DIM,
                        .rt_dim    = SPEC_RT_DIM,
                        .kt_dim    = SPEC_KT_DIM,
                        .fidelity  = MATH_FIDELITY,
                        .dst_sync  = dest_sync,
                        .throttle  = THROTTLE_LEVEL,
                        .row_mop   = SPEC_ROW_MOP,
                        .k_gt_1    = SPEC_K_GT_1,
                        .transpose = UNPACK_TRANSPOSE_FACES != 0,
                        .in0_shape = in0_tensor_shape,
                        .in1_shape = in1_tensor_shape,
                        .in0_fmt   = SPEC_IN0_FMT,
                        .in1_fmt   = SPEC_IN1_FMT,
                        .dst_fmt   = SPEC_DST_FMT,
                    };
                    _llk_math_matmul_block_<spec_cfg>(DST_INDEX, KT_DIM);
#elif MATMUL_SPEC_MODE == 4
                    _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, false>(DST_INDEX, CT_DIM, RT_DIM, KT_DIM);
#elif MATMUL_SPEC_MODE == 5
                    constexpr ckernel::MatmulConfig spec_cfg {
                        .ct_dim    = SPEC_CT_DIM,
                        .rt_dim    = SPEC_RT_DIM,
                        .kt_dim    = SPEC_KT_DIM,
                        .fidelity  = MATH_FIDELITY,
                        .dst_sync  = dest_sync,
                        .throttle  = THROTTLE_LEVEL,
                        .row_mop   = false,
                        .k_gt_1    = SPEC_K_GT_1,
                        .transpose = UNPACK_TRANSPOSE_FACES != 0,
                        .in0_shape = in0_tensor_shape,
                        .in1_shape = in1_tensor_shape,
                        .in0_fmt   = SPEC_IN0_FMT,
                        .in1_fmt   = SPEC_IN1_FMT,
                        .dst_fmt   = SPEC_DST_FMT,
                    };
                    _llk_math_matmul_no_mop_static_<spec_cfg>(DST_INDEX, KT_DIM);
#endif
                    if constexpr (PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    _llk_math_matmul_uninit_();
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t TILE_SIZE_PACK     = params.TILE_SIZE_PACK;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res              = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            formats.pack_src,
            formats.pack_dst,
            TILE_SIZE_PACK,
            in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
            TILE_C_DIM,
            num_faces,
            PARTIAL_FACE_PACK);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(
            formats.pack_dst, in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, TILE_C_DIM, num_faces);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
        }
        else
        {
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_Res[NUM_BLOCKS * NUM_TILES_IN_BLOCK - 1])), "pack result buffer top address is outside L1");
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
                    {
                        _llk_packer_wait_for_math_done_();
                    }
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                            DST_INDEX + tile, L1_ADDRESS(buffer_Res[block * NUM_TILES_IN_BLOCK + tile]));
                    }
                    if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE || PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
