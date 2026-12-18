// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// BH full fast-tilize: unpack + math + pack → standard tilized output.
// Supports arbitrary ct_dim >= 2 via stride-preserving unit_dim={4,2,3}.
// Width 1 uses standard tilize fallback.
// Supports PERF_RUN_TYPE for performance measurements.
// REINIT_PER_ROW moves the fast-tilize init and uninit of every thread into
// TILE_LOOP around each row, the init -> row -> uninit cycle that pool2d and
// modulated_deform_conv2d run per tile row; hw_configure stays in INIT and the
// last row's uninit stays in UNINIT.
// CONFIGURE_REMAP=false selects the skip-remap math init (fast_tilize_init_skip_remap).

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"

std::uint32_t unp_cfg_context          = 0;
std::uint32_t pack_sync_tile_dst_ptr   = 0;
std::uint32_t math_sync_tile_dst_index = 0;

// Row decomposition: split ct_dim into {4, 2, 3} unit sequence.
// Each unit produces the same DEST layout (stale gaps for unused W positions).
constexpr std::uint32_t MAX_UNITS_PER_ROW = 16;

inline std::uint32_t decompose_row(const std::uint32_t ct_dim, std::uint32_t unit_dims[MAX_UNITS_PER_ROW])
{
    std::uint32_t n4  = ct_dim / 4;
    std::uint32_t rem = ct_dim % 4;
    std::uint32_t idx = 0;

    if (rem == 1 && n4 > 0)
    {
        n4--;
        rem = 5; // rewrite 4+1 as 2+3
    }

    for (std::uint32_t i = 0; i < n4; i++)
    {
        unit_dims[idx++] = 4;
    }

    if (rem == 2)
    {
        unit_dims[idx++] = 2;
    }
    else if (rem == 3)
    {
        unit_dims[idx++] = 3;
    }
    else if (rem == 5)
    {
        unit_dims[idx++] = 2;
        unit_dims[idx++] = 3;
    }
    return idx;
}

#ifdef LLK_TRISC_UNPACK

#include "experimental/llk_unpack_fast_tilize.h"
#include "llk_unpack_common.h"
#include "llk_unpack_tilize.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
    const Operand& buffer_A          = params.buffer_A;
#endif
    // Only a thread that runs the real loop in this run type re-inits per row; a mocked
    // or idle thread keeps its init in INIT and its uninit at the end.
    constexpr bool per_row_init = REINIT_PER_ROW && PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE;
    const auto fast_tilize_uninit = [&]() { _llk_unpack_fast_tilize_uninit_<is_fp32_dest_acc_en>(); };
    // Row-only contract: one row of tiles per call. Multi-row iteration belongs
    // in the caller. See fast_tilize_metal_api_test.cpp for the reference pattern.
#ifdef SPEED_OF_LIGHT
    static_assert(BLOCK_RT_DIM == 1, "fast_tilize_bh_test: row-only — set BLOCK_RT_DIM=1");
    static_assert(BLOCK_CT_DIM > 1 || PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "fast_tilize width-1 fallback implements L1_TO_L1 only");
#endif

    std::uint32_t unit_dims[MAX_UNITS_PER_ROW];
    std::uint32_t units_per_row = decompose_row(BLOCK_CT_DIM, unit_dims);

    // Width 1 fallback
    if (BLOCK_CT_DIM == 1)
    {
        {
            START_PERF_MEASURE("INIT")
            _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
                formats.unpack_A_src,
                formats.unpack_B_src,
                formats.unpack_A_dst,
                formats.unpack_B_dst,
                FACE_R_DIM,
                FACE_R_DIM,
                4 /* unpA_num_faces */,
                4 /* unpB_num_faces */);
            _llk_unpack_tilize_init_(formats.unpack_A_src, formats.unpack_A_dst, BLOCK_CT_DIM, FACE_R_DIM, false /* narrow_tile */);
            PROFILER_SYNC();
        }
        {
            START_PERF_MEASURE("TILE_LOOP")
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _llk_unpack_tilize_(
                    L1_ADDRESS(buffer_A[0]), 0, formats.unpack_A_src, formats.unpack_A_dst, FACE_R_DIM, 4 /* num_faces */, false /* narrow_tile */);
            }
            PROFILER_SYNC();
        }
        {
            ZONE_SCOPED("UNINIT")
            _llk_unpack_tilize_uninit_(formats.unpack_A_dst, ckernel::tensor_shape_from_num_faces(ckernel::MAX_FACE_R_DIM, 4 /* num_faces */));
            PROFILER_SYNC();
        }
        return;
    }

    // Fast-tilize uses compat 16-bit DEST. When dest_acc=Yes, format inference
    // may derive a 32-bit unpack_A_dst (e.g. Tf32). Override to Float16_b so the
    // unpack produces 16-bit SrcA data and CH1_Z stride is correct.
    const std::uint32_t unpack_dst = is_fp32_dest_acc_en ? ckernel::to_underlying(DataFormat::Float16_b) : formats.unpack_A_dst;
    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            formats.unpack_A_src,
            formats.unpack_B_src,
            unpack_dst,
            formats.unpack_B_dst,
            FACE_R_DIM,
            FACE_R_DIM,
            4 /* unpA_num_faces */,
            4 /* unpB_num_faces */);
        if constexpr (!per_row_init)
        {
            _llk_unpack_fast_tilize_init_(unpack_dst, BLOCK_CT_DIM, unit_dims[0]);
        }
        // Base address is programmed per-call inside _llk_unpack_fast_tilize_block_
        // via _llk_unpack_configure_single_address_ (respects current cfg context).
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            // Each unit produces 4 dvalids regardless of unit_dim
            _perf_unpack_stream_set_valid<true, false, PERF_RUN_TYPE>(units_per_row * 4 * LOOP_FACTOR);
        }
        else
        {
            std::uint32_t prev_chunk = unit_dims[0];
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if constexpr (per_row_init)
                {
                    // Like metal's fast_tilize_block, every row starts at prev_chunk 0, so its first chunk always reinits.
                    _llk_unpack_fast_tilize_init_(unpack_dst, BLOCK_CT_DIM, unit_dims[0]);
                    prev_chunk = 0;
                }
                std::uint32_t col_offset = 0;
                for (std::uint32_t u = 0; u < units_per_row; u++)
                {
                    std::uint32_t chunk = unit_dims[u];
                    if (chunk != prev_chunk)
                    {
                        _llk_unpack_fast_tilize_reinit_xdim_(chunk);
                        prev_chunk = chunk;
                    }
                    const std::uint32_t col_datum_offset = col_offset * TILE_C_DIM;
                    const std::uint32_t chunk_base       = L1_ADDRESS(buffer_A[0]) + (SCALE_DATUM_SIZE(formats.unpack_A_src, col_datum_offset) >> 4);
                    _llk_unpack_fast_tilize_block_(chunk_base, 0 /* tile_index */, formats.unpack_A_src, chunk, 4 /* num_faces */);
                    col_offset += chunk;
                }
                // The last row's uninit runs in UNINIT, so every thread fills that zone.
                if constexpr (per_row_init)
                {
                    if (loop + 1 < LOOP_FACTOR)
                    {
                        fast_tilize_uninit();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        // Every thread uninits once here: the tail uninit, or the last row's under REINIT_PER_ROW.
        ZONE_SCOPED("UNINIT")
        fast_tilize_uninit();
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_fast_tilize.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
#endif
    // Only a thread that runs the real loop in this run type re-inits per row; a mocked
    // or idle thread keeps its init in INIT and its uninit at the end.
    constexpr bool per_row_init = REINIT_PER_ROW && PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::UNPACK_ISOLATE;
    const auto fast_tilize_uninit = [&]() { _llk_math_fast_tilize_uninit_<is_fp32_dest_acc_en>(formats.math); };
#ifdef SPEED_OF_LIGHT
    static_assert(BLOCK_RT_DIM == 1, "fast_tilize_bh_test: row-only — set BLOCK_RT_DIM=1");
    static_assert(BLOCK_CT_DIM > 1 || PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "fast_tilize width-1 fallback implements L1_TO_L1 only");
#endif
    constexpr std::uint32_t unit_dim = 4;

    std::uint32_t unit_dims[MAX_UNITS_PER_ROW];
    std::uint32_t units_per_row = decompose_row(BLOCK_CT_DIM, unit_dims);

    // Width 1 fallback
    if (BLOCK_CT_DIM == 1)
    {
        {
            START_PERF_MEASURE("INIT")
            _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
            _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
            _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false, PackMode::Tilize>(
                ckernel::DEFAULT_TENSOR_SHAPE, formats.math);
            PROFILER_SYNC();
        }
        {
            START_PERF_MEASURE("TILE_LOOP")
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
                _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, DstSync::SyncHalf, is_fp32_dest_acc_en>(
                    0 /* dst_index */, formats.math, formats.math, ckernel::DEFAULT_TENSOR_SHAPE);
                _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
            }
            PROFILER_SYNC();
        }
        {
            ZONE_SCOPED("UNINIT")
            PROFILER_SYNC();
        }
        return;
    }

    if constexpr (!CONFIGURE_REMAP)
    {
        // Skip-remap callers rely on an earlier op having enabled the Dest remap.
        // Stand in for that op here, outside the zones.
        _llk_math_reconfig_remap_(true /* remap_enable */);
    }
    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(formats.math, formats.math);
        if constexpr (!per_row_init)
        {
            _llk_math_fast_tilize_init_<is_fp32_dest_acc_en, CONFIGURE_REMAP>(formats.math);
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            // Intentionally empty: MATH_PACK SEMINITs to max 2, so posting one credit per unit hangs pack
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            _perf_math_stream_clear_valid<true, false, PERF_RUN_TYPE>(units_per_row * 4 * LOOP_FACTOR);
        }
        else
        {
            // Math is completely unchanged — same MOP for all unit_dims.
            // Each unit consumes 4 dvalids and fills a full DEST half-bank.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if constexpr (per_row_init)
                {
                    _llk_math_fast_tilize_init_<is_fp32_dest_acc_en, CONFIGURE_REMAP>(formats.math);
                }
                for (std::uint32_t u = 0; u < units_per_row; u++)
                {
                    _llk_math_wait_for_dest_available_<DstSync::SyncHalf>();
                    _llk_math_fast_tilize_block_<is_fp32_dest_acc_en>(0, formats.math, unit_dim);
                    _llk_math_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                }
                // The last row's uninit runs in UNINIT, so every thread fills that zone.
                if constexpr (per_row_init)
                {
                    if (loop + 1 < LOOP_FACTOR)
                    {
                        fast_tilize_uninit();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
    {
        // Every thread uninits once here: the tail uninit, or the last row's under REINIT_PER_ROW.
        ZONE_SCOPED("UNINIT")
        fast_tilize_uninit();
        PROFILER_SYNC();
    }
}

#endif

#ifdef LLK_TRISC_PACK

#include "experimental/llk_pack_fast_tilize.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const std::uint32_t BLOCK_CT_DIM = params.BLOCK_CT_DIM;
    const Operand& buffer_Res        = params.buffer_Res;
#endif
    // Only a thread that runs the real loop in this run type re-inits per row; a mocked
    // or idle thread keeps its init in INIT and its uninit at the end.
    constexpr bool per_row_init = REINIT_PER_ROW && PERF_RUN_TYPE != PerfRunType::UNPACK_ISOLATE && PERF_RUN_TYPE != PerfRunType::MATH_ISOLATE;
#ifdef SPEED_OF_LIGHT
    static_assert(BLOCK_RT_DIM == 1, "fast_tilize_bh_test: row-only — set BLOCK_RT_DIM=1");
    static_assert(BLOCK_CT_DIM > 1 || PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "fast_tilize width-1 fallback implements L1_TO_L1 only");
#endif

    std::uint32_t unit_dims[MAX_UNITS_PER_ROW];
    std::uint32_t units_per_row = decompose_row(BLOCK_CT_DIM, unit_dims);

    constexpr bool pack_free_runs = (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE);
    const auto fast_tilize_uninit = [&]()
    {
        // Without section done nothing drains the packer before the uninit rewrites its config.
        if constexpr (pack_free_runs)
        {
            TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::PACK);
        }
        _llk_pack_fast_tilize_uninit_<DstSync::SyncHalf, is_fp32_dest_acc_en>(formats.pack_dst, FACE_R_DIM, 4 /* num_faces */, formats.pack_src);
    };

    const std::uint32_t total_tiles = BLOCK_CT_DIM;
    const std::uint32_t tile_bytes  = GET_L1_HEADERLESS_TILE_SIZE(formats.pack_dst) << 4;

    // Guard tile sentinel: gated by NUM_GUARD_TILES runtime param.
#ifndef SPEED_OF_LIGHT
    const std::uint32_t NUM_GUARD = params.NUM_GUARD_TILES;
#else
    constexpr std::uint32_t NUM_GUARD = NUM_GUARD_TILES;
#endif
    if (NUM_GUARD > 0)
    {
        for (std::uint32_t g = 0; g < NUM_GUARD; g++)
        {
            volatile std::uint16_t* guard = reinterpret_cast<volatile std::uint16_t*>(buffer_Res[total_tiles + g]);
            for (std::uint32_t i = 0; i < tile_bytes / 2; i++)
            {
                guard[i] = 0xACAF;
            }
        }
    }

    // Width 1 fallback
    if (BLOCK_CT_DIM == 1)
    {
        {
            START_PERF_MEASURE("INIT")
            _llk_pack_dest_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
            _llk_pack_hw_configure_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                formats.pack_src, formats.pack_dst, SCALE_DATUM_SIZE(formats.pack_dst, TILE_C_DIM * TILE_R_DIM));
            _llk_pack_init_<ckernel::PackMode::Tilize, false /* zero_output */, false /* skip_addrmod_config */, false /* skip_packer_strides */>(
                formats.pack_src, FACE_R_DIM, TILE_C_DIM, 4 /* num_faces */, 1 /* num_tiles */, false /* skip_bh_tilize_workaround */);
            PROFILER_SYNC();
        }
        {
            START_PERF_MEASURE("TILE_LOOP")
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _llk_packer_wait_for_math_done_();
                _llk_pack_<DstSync::SyncHalf, is_fp32_dest_acc_en, ckernel::PackMode::Default>(0, L1_ADDRESS(buffer_Res[0]));
                _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
            }
            PROFILER_SYNC();
        }
        {
            ZONE_SCOPED("UNINIT")
            PROFILER_SYNC();
        }
        // Fall through to sentinel check below
    }
    else
    {
        {
            START_PERF_MEASURE("INIT")
            _llk_pack_dest_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
            _llk_pack_hw_configure_<is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                formats.pack_src, formats.pack_dst, SCALE_DATUM_SIZE(formats.pack_dst, TILE_C_DIM * TILE_R_DIM));
            if constexpr (!per_row_init)
            {
                _llk_pack_fast_tilize_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>(
                    0 /* use_32bit_dest */, formats.pack_dst, unit_dims[0], 4 /* num_faces */, formats.pack_src);
            }
            PROFILER_SYNC();
        }
        {
            START_PERF_MEASURE("TILE_LOOP")
            if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
            {
            }
            else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
            {
                for (std::uint32_t i = 0; i < units_per_row * LOOP_FACTOR; i++)
                {
                    _llk_packer_wait_for_math_done_();
                    _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                }
            }
            else
            {
                // Row-scoped pack: program destination once per row, stream chunks.
                std::uint32_t prev_udim = unit_dims[0];

                for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
                {
                    if constexpr (per_row_init)
                    {
                        // Like metal's fast_tilize_block, every row starts at prev_udim 0, so its first chunk always reinits.
                        _llk_pack_fast_tilize_init_<DstSync::SyncHalf, is_fp32_dest_acc_en>(
                            0 /* use_32bit_dest */, formats.pack_dst, unit_dims[0], 4 /* num_faces */, formats.pack_src);
                        prev_udim = 0;
                    }
                    _llk_pack_fast_tilize_row_begin_(L1_ADDRESS(buffer_Res[0]));

                    for (std::uint32_t u = 0; u < units_per_row; u++)
                    {
                        std::uint32_t udim = unit_dims[u];

                        if (udim != prev_udim)
                        {
                            _llk_pack_fast_tilize_reinit_unit_dim_(formats.pack_dst, udim);
                            prev_udim = udim;
                        }

                        if constexpr (!pack_free_runs)
                        {
                            _llk_packer_wait_for_math_done_();
                        }
                        _llk_pack_fast_tilize_row_chunk_(0 /* tile_index */, udim, 4 /* num_faces */);
                        if constexpr (!pack_free_runs)
                        {
                            _llk_pack_dest_section_done_<DstSync::SyncHalf, is_fp32_dest_acc_en>();
                        }
                    }

                    _llk_pack_fast_tilize_row_end_();
                    // The last row's uninit runs in UNINIT, so every thread fills that zone.
                    if constexpr (per_row_init)
                    {
                        if (loop + 1 < LOOP_FACTOR)
                        {
                            fast_tilize_uninit();
                        }
                    }
                }
            }
            PROFILER_SYNC();
        }
        {
            // Every thread uninits once here: the tail uninit, or the last row's under REINIT_PER_ROW.
            ZONE_SCOPED("UNINIT")
            fast_tilize_uninit();
            PROFILER_SYNC();
        }

    } // end else (fast tilize path)

    // Post-tilize: check sentinel integrity on raw uint16 level.
    if (NUM_GUARD > 1)
    {
        volatile std::uint16_t* result_tile = reinterpret_cast<volatile std::uint16_t*>(buffer_Res[total_tiles + NUM_GUARD - 1]);
        for (std::uint32_t i = 0; i < tile_bytes / 2; i++)
        {
            result_tile[i] = 0;
        }
        result_tile[0] = 0x4680; // marker

        for (std::uint32_t g = 0; g < NUM_GUARD - 1; g++)
        {
            volatile std::uint16_t* guard = reinterpret_cast<volatile std::uint16_t*>(buffer_Res[total_tiles + g]);
            std::uint32_t corrupted       = 0;
            for (std::uint32_t i = 0; i < tile_bytes / 2; i++)
            {
                if (guard[i] != 0xACAF)
                {
                    corrupted++;
                }
            }
            result_tile[g + 1] = static_cast<std::uint16_t>(corrupted);
        }
    }
}

#endif
