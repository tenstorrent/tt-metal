// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

// REINIT_PER_ROW moves each thread's fast-tilize init and uninit from the INIT zone and the kernel
// tail into TILE_LOOP, around every row of tiles: the init -> row -> uninit cycle that pool2d and
// modulated_deform_conv2d run per tile row. hw_configure stays in INIT.

// Globals
std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// SrcA/SrcB dvalid handshakes per row of tiles: one per unit_dim 2 unit and two per unit_dim 3 unit,
// so the row decomposition below always totals ceil(BLOCK_CT_DIM / 2); unit_dim 1 (BLOCK_CT_DIM == 1) uses SrcA only
inline std::uint32_t fast_tilize_src_handshakes_per_row(const std::uint32_t block_ct_dim)
{
    return (block_ct_dim + 1) / 2;
}

#ifdef LLK_TRISC_UNPACK

#include "llk_unpack_common.h"
#include "llk_unpack_tilize.h"

// the kernel algorithm is the same across all threads, with the only difference being the particular calls made to the llks
// the high level algorithm is explained here as well as in the metal compute api where it is copied from
// the kernel tilizes the input tensor of arbitrary shape (divisible by tile dimensions in both axes)
// tensor shape is defined by params.BLOCK_RT_DIM and params.BLOCK_CT_DIM which represent the number of rows and columns of tiles respectively
// they are calculated as params.BLOCK_RT_DIM = TENSOR_HEIGHT / TILE_R_DIM and params.BLOCK_CT_DIM = TENSOR_WIDTH / TILE_C_DIM
// the first two loops are part of the kernel, providing looping for the performance measurement and calling the high level algorithm for each row of tiles
// everything inside the "for (uint32_t i = 0; i < params.BLOCK_RT_DIM; i++)" loop implements the actual high level algorithm as used in the metal compute api

// the goal of the high level algorithm is to break down the params.BLOCK_CT_DIM of the input tensor into a sequence of llk calls
// using available unit_dim primitives while maximizing the utilization of the destination buffer

// principle of operation is as follows:
// params.BLOCK_CT_DIM == 1: Single call with unit_dim == 1
// params.BLOCK_CT_DIM == 2: Single call with unit_dim == 2
// params.BLOCK_CT_DIM == 3: Single call with unit_dim == 3
// params.BLOCK_CT_DIM > 3 && params.BLOCK_CT_DIM % 2 == 0: params.BLOCK_CT_DIM / 2 calls with unit_dim == 2
// params.BLOCK_CT_DIM > 3 && params.BLOCK_CT_DIM % 2 == 1: (params.BLOCK_CT_DIM - 3) / 2 calls with unit_dim == 2, plus one call with unit_dim == 3
// it is good to note that only unit_dim == 2 is called multiple times and/or with num_units > 1
// meaning that unit_dims 1 and 3 will only appear as the last call in the last dest bank

// each iteration of the while loop represents processing of a single dest bank
// the idea is to process as many tiles as possible in each iteration, except the last two
// where the aim is to balance the number of tiles processed between the two dest banks to minimize the perf hit
// depending on the number of remaining tiles, algorithm will decide how many tiles to process
// if remaining_tiles > 2 * dest_size, there will be at least two more dest banks to process so the algorithm is free to process as much tiles as possible
// if remaining_tiles > dest_size, there will be at least one more dest bank to process so the algorithm will aim to split the remaining tiles evenly
// "even_remainder" is calculated by taking half the tiles and rounding it up to be even as all dest banks except the last only use unit_dim 2
// for all valid inputs ([5, 8] and [9, 16], depending on the dest_size) the number of tiles processed in the last two dest banks will be within 2 of each other
// and number of tiles left in the last dest bank will be at least 2
// in the last iteration there are three distinct cases:
// if the number of remaining tiles is even or unit_dim == 1, the algorithm will process all remaining tiles in a single call
// if the number of remaining tiles is 3, the algorithm will process them in a single call with unit_dim == 3
// if the number of remaining tiles is odd and greater than 3, the algorithm will process all but the last three tiles in a single call with unit_dim == 2
// followed by a call with unit_dim == 3 for the last three tiles

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int num_faces              = params.num_faces;
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
    const std::uint32_t BLOCK_RT_DIM = params.BLOCK_RT_DIM;
    const Operand& buffer_A          = params.buffer_A;
#endif
    // Only a thread that runs the real loop in this run type re-inits per row; a mocked
    // or idle thread keeps its init in INIT and its uninit at the end.
    constexpr bool per_row_init = REINIT_PER_ROW && PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE;
    const std::uint32_t unit_dim = BLOCK_CT_DIM == 1 ? 1 : 2;
    const auto fast_tilize_init  = [&]() { _llk_unpack_fast_tilize_init_(formats.unpack_A_dst, BLOCK_CT_DIM); };

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            formats.unpack_A_dst,
            formats.unpack_B_dst,
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces),
            ckernel::make_tensor_shape_from_legacy(FACE_R_DIM, num_faces));
        if constexpr (!per_row_init)
        {
            fast_tilize_init();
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
            const std::uint32_t handshakes = fast_tilize_src_handshakes_per_row(BLOCK_CT_DIM) * BLOCK_RT_DIM * LOOP_FACTOR;
            if (BLOCK_CT_DIM == 1)
            {
                _perf_unpack_stream_set_valid<true, false, PERF_RUN_TYPE>(handshakes);
            }
            else
            {
                _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(handshakes);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < static_cast<std::uint32_t>(LOOP_FACTOR); loop++)
            {
                for (std::uint32_t i = 0; i < BLOCK_RT_DIM; i++)
                {
                    if constexpr (per_row_init)
                    {
                        fast_tilize_init();
                    }
                    std::uint32_t read_offset = i * BLOCK_CT_DIM * TILE_R_DIM;

                    std::uint32_t packed_tiles    = 0;
                    std::uint32_t remaining_tiles = BLOCK_CT_DIM;
                    std::uint32_t bank_density    = num_faces == 2 ? 2 : 1; // 16x32 tiny tiles can fit twice as many tiles in a single dest bank
                    std::uint32_t dest_size       = is_fp32_dest_acc_en ? 4 * bank_density : 8 * bank_density;
                    std::uint32_t num_units       = dest_size / unit_dim;

                    while (packed_tiles < BLOCK_CT_DIM)
                    {
                        const std::uint32_t tile_index = read_offset + packed_tiles;
                        if (remaining_tiles > 2 * dest_size)
                        {
                            _llk_unpack_fast_tilize_block_(
                                L1_ADDRESS(buffer_A[0]), tile_index, formats.unpack_A_src, unit_dim, num_units, BLOCK_CT_DIM, num_faces);
                            packed_tiles += dest_size;
                            remaining_tiles -= dest_size;
                        }
                        else if (remaining_tiles > dest_size)
                        {
                            const std::uint32_t even_remainder = remaining_tiles / 2 + ((remaining_tiles / 2) % 2);
                            num_units                          = even_remainder / unit_dim;
                            _llk_unpack_fast_tilize_block_(
                                L1_ADDRESS(buffer_A[0]), tile_index, formats.unpack_A_src, unit_dim, num_units, BLOCK_CT_DIM, num_faces);
                            packed_tiles += even_remainder;
                            remaining_tiles -= even_remainder;
                        }
                        else
                        {
                            if (remaining_tiles % 2 == 0 || unit_dim == 1)
                            {
                                num_units = remaining_tiles / unit_dim;
                                _llk_unpack_fast_tilize_block_(
                                    L1_ADDRESS(buffer_A[0]), tile_index, formats.unpack_A_src, unit_dim, num_units, BLOCK_CT_DIM, num_faces);
                            }
                            else if (remaining_tiles == 3)
                            {
                                _llk_unpack_fast_tilize_block_(L1_ADDRESS(buffer_A[0]), tile_index, formats.unpack_A_src, 3, 1, BLOCK_CT_DIM, num_faces);
                            }
                            else
                            {
                                num_units = (remaining_tiles - 3) / unit_dim;
                                _llk_unpack_fast_tilize_block_(
                                    L1_ADDRESS(buffer_A[0]), tile_index, formats.unpack_A_src, unit_dim, num_units, BLOCK_CT_DIM, num_faces);
                                _llk_unpack_fast_tilize_block_(
                                    L1_ADDRESS(buffer_A[0]), tile_index + remaining_tiles - 3, formats.unpack_A_src, 3, 1, BLOCK_CT_DIM, num_faces);
                            }
                            packed_tiles += remaining_tiles;
                            remaining_tiles = 0;
                        }
                    }
                    if constexpr (per_row_init)
                    {
                        _llk_unpack_fast_tilize_uninit_<is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    if constexpr (!per_row_init)
    {
        _llk_unpack_fast_tilize_uninit_<is_fp32_dest_acc_en>();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_fast_tilize.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int num_faces              = params.num_faces;
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
    const std::uint32_t BLOCK_RT_DIM = params.BLOCK_RT_DIM;
#endif
    // Only a thread that runs the real loop in this run type re-inits per row; a mocked
    // or idle thread keeps its init in INIT and its uninit at the end.
    constexpr bool per_row_init = REINIT_PER_ROW && PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::UNPACK_ISOLATE;
    const std::uint32_t unit_dim = BLOCK_CT_DIM == 1 ? 1 : 2;
    const auto fast_tilize_init  = [&]() { _llk_math_fast_tilize_init_(formats.math, unit_dim); };

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        if constexpr (!per_row_init)
        {
            fast_tilize_init();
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
            const std::uint32_t handshakes = fast_tilize_src_handshakes_per_row(BLOCK_CT_DIM) * BLOCK_RT_DIM * LOOP_FACTOR;
            if (BLOCK_CT_DIM == 1)
            {
                _perf_math_stream_clear_valid<true, false, PERF_RUN_TYPE>(handshakes);
            }
            else
            {
                _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(handshakes);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < static_cast<std::uint32_t>(LOOP_FACTOR); loop++)
            {
                for (std::uint32_t i = 0; i < BLOCK_RT_DIM; i++)
                {
                    if constexpr (per_row_init)
                    {
                        fast_tilize_init();
                    }
                    std::uint32_t packed_tiles    = 0;
                    std::uint32_t remaining_tiles = BLOCK_CT_DIM;
                    std::uint32_t bank_density    = num_faces == 2 ? 2 : 1; // 16x32 tiny tiles can fit twice as many tiles in a single dest bank
                    std::uint32_t dest_size       = is_fp32_dest_acc_en ? 4 * bank_density : 8 * bank_density;
                    std::uint32_t num_units       = dest_size / unit_dim;

                    while (packed_tiles < BLOCK_CT_DIM)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
                        }

                        if (remaining_tiles > 2 * dest_size)
                        {
                            _llk_math_fast_tilize_block_(0, formats.math, unit_dim, num_units, num_faces);
                            packed_tiles += dest_size;
                            remaining_tiles -= dest_size;
                        }
                        else if (remaining_tiles > dest_size)
                        {
                            const std::uint32_t even_remainder = remaining_tiles / 2 + ((remaining_tiles / 2) % 2);
                            num_units                          = even_remainder / unit_dim;
                            _llk_math_fast_tilize_block_(0, formats.math, unit_dim, num_units, num_faces);
                            packed_tiles += even_remainder;
                            remaining_tiles -= even_remainder;
                        }
                        else
                        {
                            if (remaining_tiles % 2 == 0 || unit_dim == 1)
                            {
                                num_units = remaining_tiles / unit_dim;
                                _llk_math_fast_tilize_block_(0, formats.math, unit_dim, num_units, num_faces);
                            }
                            else if (remaining_tiles == 3)
                            {
                                _llk_math_fast_tilize_block_(0, formats.math, 3, 1, num_faces);
                            }
                            else
                            {
                                num_units = (remaining_tiles - 3) / unit_dim;
                                _llk_math_fast_tilize_block_(0, formats.math, unit_dim, num_units, num_faces);
                                LLK_ASSERT(
                                    (remaining_tiles - 3 < get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                    "remaining_tiles - 3 exceeds max dest tiles");
                                _llk_math_fast_tilize_block_(remaining_tiles - 3, formats.math, 3, 1, num_faces);
                            }
                            packed_tiles += remaining_tiles;
                            remaining_tiles = 0;
                        }

                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                        }
                    }
                    if constexpr (per_row_init)
                    {
                        _llk_math_fast_tilize_uninit_<is_fp32_dest_acc_en>(formats.math);
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    if constexpr (!per_row_init)
    {
        _llk_math_fast_tilize_uninit_<is_fp32_dest_acc_en>(formats.math);
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "llk_pack.h"
#include "llk_pack_common.h"
#include "llk_pack_fast_tilize.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const int num_faces              = params.num_faces;
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
    const std::uint32_t BLOCK_RT_DIM = params.BLOCK_RT_DIM;
    const Operand& buffer_Res        = params.buffer_Res;
#endif
    // Only a thread that runs the real loop in this run type re-inits per row; a mocked
    // or idle thread keeps its init in INIT and its uninit at the end.
    constexpr bool per_row_init = REINIT_PER_ROW && PERF_RUN_TYPE != PerfRunType::UNPACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE;

    std::uint32_t use_32bit_dest = formats.unpack_A_dst == ckernel::to_underlying(DataFormat::Tf32);
    const std::uint32_t unit_dim = BLOCK_CT_DIM == 1 ? 1 : 2;
    const auto fast_tilize_init  = [&]() { _llk_pack_fast_tilize_init_<DstSync::SyncHalf>(use_32bit_dest, formats.pack_dst, unit_dim, num_faces); };
    {
        START_PERF_MEASURE("INIT")
        _llk_pack_dest_init_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>();
        _llk_pack_hw_configure_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(
            formats.pack_src, formats.pack_dst, SCALE_DATUM_SIZE(formats.pack_dst, TILE_C_DIM * TILE_R_DIM));
        if constexpr (!per_row_init)
        {
            fast_tilize_init();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
        }
        else
        {
            constexpr bool sync_with_math = PERF_RUN_TYPE == PerfRunType::L1_TO_L1;
            for (std::uint32_t loop = 0; loop < static_cast<std::uint32_t>(LOOP_FACTOR); loop++)
            {
                for (std::uint32_t i = 0; i < BLOCK_RT_DIM; i++)
                {
                    if constexpr (per_row_init)
                    {
                        fast_tilize_init();
                    }
                    std::uint32_t write_offset = i * BLOCK_CT_DIM;

                    std::uint32_t packed_tiles    = 0;
                    std::uint32_t remaining_tiles = BLOCK_CT_DIM;
                    std::uint32_t bank_density    = num_faces == 2 ? 2 : 1; // 16x32 tiny tiles can fit twice as many tiles in a single dest bank
                    std::uint32_t dest_size       = is_fp32_dest_acc_en ? 4 * bank_density : 8 * bank_density;
                    std::uint32_t num_units       = dest_size / unit_dim;

                    while (packed_tiles < BLOCK_CT_DIM)
                    {
                        if constexpr (sync_with_math)
                        {
                            _llk_packer_wait_for_math_done_();
                        }

                        const std::uint32_t tile_index = write_offset + packed_tiles / bank_density;
                        if (remaining_tiles > 2 * dest_size)
                        {
                            _llk_pack_fast_tilize_block_(0, L1_ADDRESS(buffer_Res[tile_index]), unit_dim, num_units, num_faces);
                            packed_tiles += dest_size;
                            remaining_tiles -= dest_size;
                        }
                        else if (remaining_tiles > dest_size)
                        {
                            const std::uint32_t even_remainder = remaining_tiles / 2 + ((remaining_tiles / 2) % 2);
                            num_units                          = even_remainder / unit_dim;
                            _llk_pack_fast_tilize_block_(0, L1_ADDRESS(buffer_Res[tile_index]), unit_dim, num_units, num_faces);
                            packed_tiles += even_remainder;
                            remaining_tiles -= even_remainder;
                        }
                        else
                        {
                            if (remaining_tiles % 2 == 0 || unit_dim == 1)
                            {
                                num_units = remaining_tiles / unit_dim;
                                _llk_pack_fast_tilize_block_(0, L1_ADDRESS(buffer_Res[tile_index]), unit_dim, num_units, num_faces);
                            }
                            else if (remaining_tiles == 3)
                            {
                                _llk_pack_fast_tilize_block_(0, L1_ADDRESS(buffer_Res[tile_index]), 3, 1, num_faces);
                            }
                            else
                            {
                                num_units = (remaining_tiles - 3) / unit_dim;
                                _llk_pack_fast_tilize_block_(0, L1_ADDRESS(buffer_Res[tile_index]), unit_dim, num_units, num_faces);
                                LLK_ASSERT(
                                    (remaining_tiles - 3 < get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>()),
                                    "remaining_tiles - 3 exceeds max dest tiles");
                                _llk_pack_fast_tilize_block_(remaining_tiles - 3, L1_ADDRESS(buffer_Res[tile_index + remaining_tiles - 3]), 3, 1, num_faces);
                            }
                            packed_tiles += remaining_tiles;
                            remaining_tiles = 0;
                        }

                        // PACK_ISOLATE also releases every section, as tile_regs_release does in production.
                        if constexpr (sync_with_math || PERF_PACK_SECTION_RELEASE)
                        {
                            _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                        }
                    }
                    if constexpr (per_row_init)
                    {
                        // The Wormhole pack uninit starts with its own STALLWAIT(STALL_CFG, PACK).
                        _llk_pack_fast_tilize_uninit_<DstSync::SyncHalf, is_fp32_dest_acc_en>(
                            formats.pack_dst, ckernel::make_tensor_shape_from_legacy_narrow(FACE_R_DIM, num_faces, false /*narrow_tile*/));
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    if constexpr (!per_row_init)
    {
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
        }
        _llk_pack_fast_tilize_uninit_<DstSync::SyncHalf, is_fp32_dest_acc_en>(
            formats.pack_dst, ckernel::make_tensor_shape_from_legacy_narrow(FACE_R_DIM, num_faces, false /*narrow_tile*/));
    }
}

#endif
