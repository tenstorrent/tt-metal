// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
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

// perf_matmul passes MATMUL_FULL_TILES (test_matmul.py): every operand is a full 4-face tile, so INIT takes literal tile
// arguments, as the former perf_matmul kernel did. Runtime ones cost 35-50 cycles of INIT (about +15%) there; the other
// tests keep the runtime-argument INIT.
#ifdef MATMUL_FULL_TILES
constexpr bool MATMUL_FULL_TILES_V = true;
#else
constexpr bool MATMUL_FULL_TILES_V = false;
#endif

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common.h"

// Out of line on purpose: inlined into run_kernel, the ring paths change its register allocation and slow the real-buffer
// loop below by 1-2% on short blocks (every point of the perf gate that regressed that way is back within noise).
// ANY_PARTIAL_FACE=false passes literal false so the compiler drops the partial-face paths of _llk_unpack_AB_matmul_;
// runtime flags there cost about 10 cycles per K step on short blocks.
template <bool ANY_PARTIAL_FACE, bool PERF_RING>
__attribute__((noinline)) void unpack_tile_loop(
    std::uint32_t loop_factor,
    int num_blocks,
    std::uint32_t addr_a,
    std::uint32_t addr_b,
    std::uint32_t tile_size_a,
    std::uint32_t tile_size_b,
    bool partial_face_a,
    bool partial_face_b,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim)
{
    for (std::uint32_t loop = 0; loop < loop_factor; loop++)
    {
        for (int block = 0; block < num_blocks; ++block)
        {
            for (std::uint32_t j = 0; j < kt_dim; j++)
            {
                _llk_unpack_AB_matmul_<>(
                    addr_a,
                    addr_b,
                    PERF_RING ? 0 : j,
                    PERF_RING ? 0 : j * ct_dim,
                    tile_size_b,
                    tile_size_a,
                    ANY_PARTIAL_FACE && partial_face_b,
                    ANY_PARTIAL_FACE && partial_face_a,
                    ct_dim,
                    rt_dim,
                    kt_dim);
            }
        }
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif

#ifndef SPEED_OF_LIGHT
    const std::uint32_t in0_tile_r_dim = params.in0_tile_r_dim;
    const std::uint32_t in1_tile_r_dim = params.in1_tile_r_dim;

    const bool PARTIAL_FACE_A = params.PARTIAL_FACE_A;
    const bool PARTIAL_FACE_B = params.PARTIAL_FACE_B;

    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t TILE_SIZE_UNPACK_A = params.TILE_SIZE_UNPACK_A;
    const std::uint32_t TILE_SIZE_UNPACK_B = params.TILE_SIZE_UNPACK_B;
    const std::uint32_t num_faces_A        = params.num_faces_A;
    const std::uint32_t num_faces_B        = params.num_faces_B;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const int NUM_BLOCKS              = params.NUM_BLOCKS;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
    const Operand& buffer_A           = params.buffer_A;
    const Operand& buffer_B           = params.buffer_B;
#endif

    {
        START_PERF_MEASURE("INIT")
        if constexpr (MATMUL_FULL_TILES_V)
        {
            _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
                formats.unpack_A_src,
                formats.unpack_B_src,
                formats.unpack_A_dst,
                formats.unpack_B_dst,
                FACE_R_DIM,
                FACE_R_DIM,
                4, // in1
                4, // in0
                TILE_SIZE_UNPACK_B,
                TILE_SIZE_UNPACK_A);
            _llk_unpack_AB_matmul_init_<>(UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM, KT_DIM, FACE_R_DIM, FACE_R_DIM, 4, 4, false, false);
        }
        else
        {
            _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
                formats.unpack_A_src,
                formats.unpack_B_src,
                formats.unpack_A_dst,
                formats.unpack_B_dst,
                in1_tile_r_dim < FACE_R_DIM ? in1_tile_r_dim : FACE_R_DIM,
                in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
                num_faces_B, // in1
                num_faces_A, // in0
                TILE_SIZE_UNPACK_B,
                TILE_SIZE_UNPACK_A);
            _llk_unpack_AB_matmul_init_<>(
                UNPACK_TRANSPOSE_FACES,
                CT_DIM,
                RT_DIM,
                KT_DIM,
                in1_tile_r_dim < FACE_R_DIM ? in1_tile_r_dim : FACE_R_DIM,
                in0_tile_r_dim < FACE_R_DIM ? in0_tile_r_dim : FACE_R_DIM,
                num_faces_B,     // in1
                num_faces_A,     // in0
                PARTIAL_FACE_B,  // in1
                PARTIAL_FACE_A); // in0
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            _perf_unpack_matmul_mock<PERF_RUN_TYPE>(LOOP_FACTOR, RT_DIM, KT_DIM, CT_DIM, NUM_BLOCKS);
            return;
        }
        else
        {
            // Perf (LOOP_FACTOR > 1) starts every K step at tile 0 of the PERF_ADDRESS ring. _llk_unpack_AB_matmul_
            // still strides A by KT_DIM per output row, so tall blocks run into the B/C/output rings.
            const bool perf_ring       = LOOP_FACTOR > 1;
            // Short K walks the ring like the real buffers (j, j * ct_dim); only a block that would leave the ring
            // areas restarts every K step at tile 0 (fixed address costs ~2% on short blocks).
            // A block whose K walk stays inside the perf stimuli (test_matmul.py allocates them: RT * KT <= PERF_RING_TILES A
            // tiles, KT * CT <= 3 * PERF_RING_TILES B tiles) reads the real buffers, as the baseline does.
            const std::uint32_t ring_tiles = std::min<std::uint32_t>(RT_DIM * CT_DIM * KT_DIM, PERF_RING_TILES);
            const std::uint32_t stim_a     = RT_DIM * KT_DIM <= PERF_RING_TILES ? std::max<std::uint32_t>(RT_DIM * KT_DIM, ring_tiles) : ring_tiles;
            const std::uint32_t stim_b     = KT_DIM * CT_DIM <= 3 * PERF_RING_TILES ? std::max<std::uint32_t>(KT_DIM * CT_DIM, ring_tiles) : ring_tiles;
            const bool use_real            = !perf_ring || (RT_DIM * KT_DIM <= stim_a && KT_DIM * CT_DIM <= stim_b);
            const bool tile0_ring          = !use_real && !(RT_DIM * KT_DIM <= 4 * PERF_RING_TILES && KT_DIM * CT_DIM <= 3 * PERF_RING_TILES);
            const std::uint32_t addr_a     = use_real ? L1_ADDRESS(buffer_A[0]) : PERF_ADDRESS(PERF_INPUT_A, 0);
            const std::uint32_t addr_b     = use_real ? L1_ADDRESS(buffer_B[0]) : PERF_ADDRESS(PERF_INPUT_B, 0);
            if (!use_real)
            {
                LLK_ASSERT((RT_DIM - 1) * KT_DIM < 4 * PERF_RING_TILES && CT_DIM - 1 < 3 * PERF_RING_TILES, "unpack walk leaves the PERF_ADDRESS ring area");
            }
            else
            {
                LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_A[RT_DIM * KT_DIM - 1])), "unpack A real-buffer top address is outside L1");
                LLK_ASSERT(is_valid_L1_address(L1_ADDRESS(buffer_B[KT_DIM * CT_DIM - 1])), "unpack B real-buffer top address is outside L1");
            }
            if (use_real)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (int block = 0; block < NUM_BLOCKS; ++block)
                    {
                        for (std::uint32_t j = 0; j < KT_DIM; j++)
                        {
                            _llk_unpack_AB_matmul_<>(
                                L1_ADDRESS(buffer_A[0]),
                                L1_ADDRESS(buffer_B[0]),
                                j,
                                j * CT_DIM,
                                TILE_SIZE_UNPACK_B,
                                TILE_SIZE_UNPACK_A,
                                PARTIAL_FACE_B,
                                PARTIAL_FACE_A,
                                CT_DIM,
                                RT_DIM,
                                KT_DIM);
                        }
                    }
                }
            }
            else if (PARTIAL_FACE_A || PARTIAL_FACE_B)
            {
                if (tile0_ring)
                {
                    unpack_tile_loop<true, true>(
                        LOOP_FACTOR,
                        NUM_BLOCKS,
                        addr_a,
                        addr_b,
                        TILE_SIZE_UNPACK_A,
                        TILE_SIZE_UNPACK_B,
                        PARTIAL_FACE_A,
                        PARTIAL_FACE_B,
                        CT_DIM,
                        RT_DIM,
                        KT_DIM);
                }
                else
                {
                    unpack_tile_loop<true, false>(
                        LOOP_FACTOR,
                        NUM_BLOCKS,
                        addr_a,
                        addr_b,
                        TILE_SIZE_UNPACK_A,
                        TILE_SIZE_UNPACK_B,
                        PARTIAL_FACE_A,
                        PARTIAL_FACE_B,
                        CT_DIM,
                        RT_DIM,
                        KT_DIM);
                }
            }
            else
            {
                if (tile0_ring)
                {
                    unpack_tile_loop<false, true>(
                        LOOP_FACTOR, NUM_BLOCKS, addr_a, addr_b, TILE_SIZE_UNPACK_A, TILE_SIZE_UNPACK_B, false, false, CT_DIM, RT_DIM, KT_DIM);
                }
                else
                {
                    unpack_tile_loop<false, false>(
                        LOOP_FACTOR, NUM_BLOCKS, addr_a, addr_b, TILE_SIZE_UNPACK_A, TILE_SIZE_UNPACK_B, false, false, CT_DIM, RT_DIM, KT_DIM);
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
    const std::uint32_t in0_tile_r_dim = params.in0_tile_r_dim;
    const std::uint32_t in0_tile_c_dim = params.in0_tile_c_dim;
    const std::uint32_t in1_tile_r_dim = params.in1_tile_r_dim;
    const std::uint32_t in1_tile_c_dim = params.in1_tile_c_dim;

    const bool PARTIAL_FACE_MATH = params.PARTIAL_FACE_MATH;

    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const int DST_INDEX                    = params.DST_INDEX;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;

    const std::uint32_t CT_DIM        = params.CT_DIM;
    const std::uint32_t RT_DIM        = params.RT_DIM;
    const std::uint32_t KT_DIM        = params.KT_DIM;
    const int NUM_BLOCKS              = params.NUM_BLOCKS;
    const bool UNPACK_TRANSPOSE_FACES = params.UNPACK_TRANSPOSE_FACES;
#endif

    {
        START_PERF_MEASURE("INIT")
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        if constexpr (MATMUL_FULL_TILES_V)
        {
            _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, MATMUL_ROW_MOP>(
                TILE_R_DIM, TILE_C_DIM, TILE_R_DIM, TILE_C_DIM, false, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        }
        else
        {
            _llk_math_matmul_init_<MATH_FIDELITY, THROTTLE_LEVEL, MATMUL_ROW_MOP>(
                in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, PARTIAL_FACE_MATH, UNPACK_TRANSPOSE_FACES, CT_DIM, RT_DIM);
        }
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
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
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
                }
            }
        }
        else
        {
            // One block at dest index 0 is every perf_matmul point. Literal arguments keep the K loop short;
            // DST_INDEX and NUM_BLOCKS as runtime values cost up to 24% on WH.
            if (DST_INDEX == 0 && NUM_BLOCKS == 1 && !MATMUL_ROW_MOP)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                    for (std::uint32_t j = 0; j < KT_DIM; j++)
                    {
                        _llk_math_matmul_<MATH_FIDELITY, THROTTLE_LEVEL>(0 /*dst_index*/, CT_DIM, RT_DIM);
                    }
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    for (int block = 0; block < NUM_BLOCKS; ++block)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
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
    const std::uint32_t in0_tile_r_dim     = params.in0_tile_r_dim;
    const bool PARTIAL_FACE_PACK           = params.PARTIAL_FACE_PACK;
    const std::uint32_t LOOP_FACTOR        = params.LOOP_FACTOR;
    const std::uint32_t TILE_SIZE_PACK     = params.TILE_SIZE_PACK;
    const int num_faces                    = params.num_faces;
    const int DST_INDEX                    = params.DST_INDEX;
    const std::uint32_t CT_DIM             = params.CT_DIM;
    const std::uint32_t RT_DIM             = params.RT_DIM;
    const int NUM_BLOCKS                   = params.NUM_BLOCKS;
    const std::uint32_t NUM_TILES_IN_BLOCK = params.NUM_TILES_IN_BLOCK;
    const Operand& buffer_Res              = params.buffer_Res;
#endif

    {
        START_PERF_MEASURE("INIT")
        if constexpr (MATMUL_FULL_TILES_V)
        {
            _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
                formats.pack_src, formats.pack_dst, TILE_SIZE_PACK, FACE_R_DIM, TILE_C_DIM, 4, false);
            _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(formats.pack_dst, FACE_R_DIM, TILE_C_DIM, 4);
        }
        else
        {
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
        }
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE || PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            return;
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (int block = 0; block < NUM_BLOCKS; ++block)
                {
                    for (std::uint32_t tile = 0; tile < CT_DIM * RT_DIM; tile++)
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en>(DST_INDEX + tile, PERF_ADDRESS(PERF_OUTPUT, tile));
                    }
                    // Wormhole: release the dest section as production's tile_regs_release does, so every section starts with drained packers
                    if constexpr (PERF_PACK_SECTION_RELEASE)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        else
        {
            // Perf (LOOP_FACTOR > 1) packs every block to the PERF_ADDRESS ring.
            const bool perf_ring = LOOP_FACTOR > 1;
            if (!perf_ring)
            {
                LLK_ASSERT(
                    is_valid_L1_address(L1_ADDRESS(buffer_Res[NUM_BLOCKS * NUM_TILES_IN_BLOCK - 1])), "pack result real-buffer top address is outside L1");
            }
            // Perf packs into the result buffer at its real address and tile stride (the baseline's), advancing block to
            // block through all output tiles; the wrap below only guards a block that would pass the end.
            const std::uint32_t res_base   = perf_ring ? L1_ADDRESS(buffer_Res[0]) : 0;
            const std::uint32_t res_step   = L1_ADDRESS(buffer_Res[1]) - L1_ADDRESS(buffer_Res[0]);
            const std::uint32_t ring_tiles = NUM_BLOCKS * NUM_TILES_IN_BLOCK;
            // One block at dest index 0 is every perf_matmul point: literal tile indices.
            if (perf_ring && DST_INDEX == 0 && NUM_BLOCKS == 1)
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    _llk_packer_wait_for_math_done_();
                    std::uint32_t ring_addr = res_base;
                    for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(tile, ring_addr);
                        ring_addr += res_step;
                    }
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
            else
            {
                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    std::uint32_t ring_addr = res_base;
                    std::uint32_t ring_used = 0;
                    for (int block = 0; block < NUM_BLOCKS; ++block)
                    {
                        _llk_packer_wait_for_math_done_();
                        if (ring_used + NUM_TILES_IN_BLOCK > ring_tiles)
                        {
                            ring_addr = res_base;
                            ring_used = 0;
                        }
                        ring_used += NUM_TILES_IN_BLOCK;
                        for (std::uint32_t tile = 0; tile < NUM_TILES_IN_BLOCK; ++tile)
                        {
                            const std::uint32_t addr = perf_ring ? ring_addr : L1_ADDRESS(buffer_Res[block * NUM_TILES_IN_BLOCK + tile]);
                            _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(DST_INDEX + tile, addr);
                            ring_addr += res_step;
                        }
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif
