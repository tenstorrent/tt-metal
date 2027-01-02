// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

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
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;

    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
    const Operand& buffer_A    = params.buffer_A;
    const Operand& buffer_B    = params.buffer_B;
#endif

    constexpr ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    constexpr ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    {
        START_PERF_MEASURE("INIT")
        // Matmul unpacks in1 into SrcA and in0 into SrcB, so in1 configures unpacker A (as mm_init does).
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_B_src,
            formats.unpack_A_src,
            formats.unpack_B_dst,
            formats.unpack_A_dst,
            in1_tensor_shape,
            in0_tensor_shape,
            TILE_SIZE_UNPACK_B,
            TILE_SIZE_UNPACK_A);
        if constexpr (dest_sync == DstSync::SyncFull)
        {
            _llk_unpack_AB_matmul_init_<0, 0, dest_sync>(
                UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, in0_tensor_shape, in1_tensor_shape, formats.unpack_A_src, formats.unpack_B_src);
        }
        else
        {
            // Only SyncFull reads the formats; loading them here would shift the SyncHalf code under test.
            _llk_unpack_AB_matmul_init_<0, 0, dest_sync>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, in0_tensor_shape, in1_tensor_shape);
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
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS);
        }
        else
        {
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_A[RT_DIM * KT_DIM - 1])), "unpack A buffer top address is outside L1");
            LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_B[KT_DIM * CT_DIM - 1])), "unpack B buffer top address is outside L1");
            const std::uint32_t addr_a = L1_ADDRESS(buffer_A[0]);
            const std::uint32_t addr_b = L1_ADDRESS(buffer_B[0]);
            // in0 and in1 tiles sit in full-size L1 slots of their own formats. Only mixed-format rows
            // (MATMUL_IN0_OWN_SLOT, full-height in0) stride in0 by its own slot, TILE_SIZE_UNPACK_A. Every other row
            // strides both by TILE_SIZE_UNPACK_B: TILE_SIZE_UNPACK_A is scaled for tiny in0, which is only swept in
            // in1's format. The choice is compile time, so those rows build a single-stride loop.
            constexpr bool in0_own_stride     = MATMUL_IN0_OWN_SLOT && in0_tile_r_dim > FACE_R_DIM;
            const std::uint32_t in0_slot_size = in0_own_stride ? TILE_SIZE_UNPACK_A : TILE_SIZE_UNPACK_B;
            LLK_ASSERT(L1_ADDRESS(buffer_A[1]) - addr_a == in0_slot_size, "in0 tiles are not one in0 slot apart");
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    // A and B are the whole matrices in L1 and every block restarts at their first tile, as a real matmul
                    // does; the unpack MOP strides A by KT_DIM per output row and B by 1 per output column from there.
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_unpack_AB_matmul_<0, 0, dest_sync>(
                            addr_a,
                            addr_b,
                            j /*tile_index_a*/,
                            j * CT_DIM /*tile_index_b*/,
                            in0_slot_size,
                            TILE_SIZE_UNPACK_B,
                            in0_tensor_shape,
                            in1_tensor_shape,
                            CT_DIM,
                            RT_DIM,
                            KT_DIM);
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

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;

    const std::uint32_t CT_DIM = params.CT_DIM;
    const std::uint32_t RT_DIM = params.RT_DIM;
    const std::uint32_t KT_DIM = params.KT_DIM;
#endif

    constexpr ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    constexpr ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);

    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, MATMUL_ROW_MOP, dest_sync>(
            in0_tensor_shape, in1_tensor_shape, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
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
                    // One block: the K loop, in Dest section DEST_SYNC. Without it (MATH_ISOLATE) no pack thread hands Dest over.
                    if constexpr (PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                    }
                    LLK_ASSERT(
                        (NUM_TILES_IN_BLOCK <= get_dest_max_tiles<dest_sync, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                        "Matmul block exceeds destination capacity");
                    if constexpr (MATMUL_ROW_MOP)
                    {
                        // Row MOP: the block's KT_DIM K steps in one call
                        _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL, MATMUL_ROW_MOP>(DST_INDEX, CT_DIM, RT_DIM, KT_DIM);
                    }
                    else
                    {
                        for (std::uint32_t j = 0; j < KT_DIM; j++)
                        {
                            _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL>(DST_INDEX, CT_DIM, RT_DIM);
                        }
                    }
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
            ckernel::make_tensor_shape_from_legacy(in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, num_faces),
            PARTIAL_FACE_PACK);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(
            formats.pack_dst, ckernel::make_tensor_shape_from_legacy(in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM, num_faces));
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
                    // One block: its tiles from Dest into the result buffer, then the Dest section done. Without the math wait
                    // (PACK_ISOLATE) no math thread hands Dest over, and the section is released only where
                    // PERF_PACK_SECTION_RELEASE says production's release is needed (Wormhole).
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
