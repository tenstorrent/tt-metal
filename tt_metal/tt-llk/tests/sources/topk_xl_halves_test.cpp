// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// SFPU topk_xl halves / quarters test (Blackhole only).
//
// Covers ckernel_sfpu_topk_xl_halves.h and ckernel_sfpu_topk_xl_quarters.h, which build a 2048-element sorted list
// from parts sorted separately (on separate cores in their intended use, on one core here):
//   * _topk_xl_add_lsb_indices_base_ / _topk_xl_add_lsb_indices_base_rt_ : index stamp with a base
//   * _topk_xl_local_sort_ool_<512 | 1024>                                : local sort of one tile
//   * _topk_xl_half_prep_ + _topk_xl_combine_halves_                      : two 1024 halves -> 2048
//   * _topk_xl_combine_quarters_ (topk_xl_rebuild_at<512> inside)         : two 512 quarters -> one prepared half
//
// TOPK_XL_HALVES_MODE:
//   0 local_sort  NUM_CHUNKS chunks of K, chunk c copied to Dest tile c, stamped and sorted there in place.
//   1 halves      two 1024 chunks in tiles 2 and 3, sorted in opposite directions, half_prep'd, combined into
//                 one 2048 list at tiles 0 and 1.
//   2 quarters    four 512 chunks in tiles 4..7, sorted in alternating directions; tiles 4,5 combine into the
//                 prepared half at tile 2 and tiles 6,7 into the one at tile 3 (opposite directions), then
//                 combine_halves into tiles 0 and 1.
// Chunk c is stamped with base (CORE_ID << 11) | (c * K) and sorted in direction FIRST_ASCENDING ^ (c & 1).
//
// Fused word: bf16 value (bits 31:16) | u16 index (bits 15:0). Dest is fp32, SyncFull: tiles 0-7.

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

constexpr bool MODE_LOCAL_SORT = TOPK_XL_HALVES_MODE == 0;
constexpr bool MODE_HALVES     = TOPK_XL_HALVES_MODE == 1;
constexpr bool MODE_QUARTERS   = TOPK_XL_HALVES_MODE == 2;
static_assert(MODE_LOCAL_SORT || MODE_HALVES || MODE_QUARTERS, "unknown TOPK_XL_HALVES_MODE");

// Elements per chunk: one chunk per Dest tile.
constexpr std::uint32_t CHUNK_K    = MODE_HALVES ? 1024 : MODE_QUARTERS ? 512 : TOPK_XL_HALVES_K;
constexpr std::uint32_t NUM_CHUNKS = MODE_HALVES ? 2 : MODE_QUARTERS ? 4 : TOPK_XL_HALVES_NUM_CHUNKS;
static_assert(CHUNK_K == 512 || CHUNK_K == 1024, "a chunk is one 512 or 1024 local sort");
static_assert(!MODE_LOCAL_SORT || (NUM_CHUNKS >= 1 && NUM_CHUNKS <= 8), "fp32 SyncFull Dest holds 8 tiles");
// The stamp is OR-packed: a position must stay below bit 11, or it spills into the core id field [15:11].
static_assert(TOPK_XL_HALVES_CORE_ID < 32, "the core id field is 5 bits, [15:11]");
static_assert(NUM_CHUNKS * CHUNK_K <= (1u << 11), "positions must fit bits [10:0] below the core id");

// Dest tile of chunk c, and of the packed result.
constexpr std::uint32_t FIRST_CHUNK_TILE = MODE_HALVES ? 2 : MODE_QUARTERS ? 4 : 0;
constexpr std::uint32_t RESULT_TILES     = MODE_LOCAL_SORT ? NUM_CHUNKS : 2;

// SrcA/SrcB valids each entry point that transposes Dst faces consumes (it waits for them, then releases them with
// CLR_AB): one per local sort, plus one per half_prep and combine_halves, or per combine_quarters and combine_halves.
constexpr std::uint32_t NUM_DUMMY_VALIDS = (MODE_HALVES || MODE_QUARTERS) ? NUM_CHUNKS + 3 : NUM_CHUNKS;

#ifdef LLK_TRISC_UNPACK

#include "ckernel_template.h"
#include "experimental/llk_unpack_A_topk_xl_copy.h"
#include "llk_unpack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_A = params.buffer_A;
#endif
    static_assert(!unpack_to_dest, "the bf16 SrcA copy path only");
    const std::uint32_t src_format = formats.unpack_A_src;
    const std::uint32_t dst_format = formats.unpack_A_dst;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            src_format, src_format, dst_format, dst_format, FACE_R_DIM, FACE_R_DIM, TILE_NUM_FACES /* unpA_num_faces */, TILE_NUM_FACES /* unpB_num_faces */);
        ckernel::_llk_unpack_topk_xl_copy_init_(src_format, dst_format);
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(NUM_CHUNKS + NUM_DUMMY_VALIDS);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t c = 0; c < NUM_CHUNKS; c++)
                {
                    TT_SETADCXX(p_setadc::UNP_A, CHUNK_K - 1 /* x_end2 */, 0x0 /* x_start */);
                    ckernel::_llk_unpack_topk_xl_copy_(L1_ADDRESS(buffer_A[c]), src_format, dst_format, CHUNK_K);
                }
                TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1 /* x_end2 */, 0x0 /* x_start */);
                for (std::uint32_t i = 0; i < NUM_DUMMY_VALIDS; i++)
                {
                    _llk_unpack_set_srcb_dummy_valid_();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "experimental/llk_math_eltwise_unary_datacopy_topk_xl_copy.h"
#include "llk_lib_math_wrappers.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "sfpu/experimental/ckernel_sfpu_topk_xl_quarters.h"
#include "topk_xl_scrub_dest.h"

using namespace ckernel;

constexpr bool chunk_ascending(const std::uint32_t c)
{
    return TOPK_XL_HALVES_FIRST_ASCENDING != ((c & 1) != 0);
}

constexpr std::uint32_t chunk_stamp_base(const std::uint32_t c)
{
    return (TOPK_XL_HALVES_CORE_ID << 11) | (c * CHUNK_K);
}

// One call site per entry point keeps the image small.
__attribute__((noinline)) void stamp_chunk_rt(const std::uint32_t c)
{
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_topk_xl_add_lsb_indices_base_rt_<CHUNK_K>, FIRST_CHUNK_TILE + c, VectorMode::RC_custom, chunk_stamp_base(c));
}

__attribute__((noinline)) void sort_chunk(const std::uint32_t c)
{
    const std::uint32_t tile = FIRST_CHUNK_TILE + c;
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_local_sort_ool_<CHUNK_K>, tile, VectorMode::RC_custom, tile, chunk_ascending(c));
}

__attribute__((noinline)) void half_prep(const std::uint32_t tile)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_half_prep_, tile, VectorMode::RC_custom, tile);
}

__attribute__((noinline)) void combine_halves()
{
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_topk_xl_combine_halves_, 0 /* dst_index */, VectorMode::RC_custom, 0u /* dst_out */, TOPK_XL_HALVES_ASCENDING);
}

template <std::uint32_t in_tile, std::uint32_t out_tile>
__attribute__((noinline)) void combine_quarters(const bool ascending)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_combine_quarters_<in_tile, out_tile>, 0 /* dst_index */, VectorMode::RC_custom, ascending);
}

__attribute__((noinline)) void topk_xl_halves_flow(const std::uint32_t math_format)
{
    ckernel::_llk_math_topk_xl_copy_init_(math_format);
    for (std::uint32_t c = 0; c < NUM_CHUNKS; c++)
    {
        ckernel::_llk_math_topk_xl_copy_(FIRST_CHUNK_TILE + c, math_format, CHUNK_K);
    }

    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_add_lsb_indices_init_();
    if constexpr (MODE_HALVES)
    {
        // The compile-time stamp, as each half's core runs it.
        _llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::_topk_xl_add_lsb_indices_base_ < TOPK_XL_HALVES_CORE_ID, chunk_stamp_base(0) & 0x7FF >, FIRST_CHUNK_TILE, VectorMode::RC_custom);
        _llk_math_eltwise_unary_sfpu_params_(
            ckernel::sfpu::_topk_xl_add_lsb_indices_base_ < TOPK_XL_HALVES_CORE_ID, chunk_stamp_base(1) & 0x7FF >, FIRST_CHUNK_TILE + 1, VectorMode::RC_custom);
    }
    else
    {
        for (std::uint32_t c = 0; c < NUM_CHUNKS; c++)
        {
            stamp_chunk_rt(c);
        }
    }

    ckernel::sfpu::_topk_xl_init_<CHUNK_K, true /* fused */>();
    for (std::uint32_t c = 0; c < NUM_CHUNKS; c++)
    {
        sort_chunk(c);
    }

    if constexpr (MODE_HALVES)
    {
        half_prep(FIRST_CHUNK_TILE);
        half_prep(FIRST_CHUNK_TILE + 1);
        combine_halves();
    }
    else if constexpr (MODE_QUARTERS)
    {
        // The two halves combine_halves takes must be sorted in opposite directions.
        combine_quarters<4, 2>(TOPK_XL_HALVES_HALF_FIRST_ASCENDING);
        combine_quarters<6, 3>(!TOPK_XL_HALVES_HALF_FIRST_ASCENDING);
        combine_halves();
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    const std::uint32_t math_format = formats.math;

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        topk_xl_scrub_dest();
        PROFILER_SYNC();
    }

    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(NUM_CHUNKS + NUM_DUMMY_VALIDS);
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_wait_for_dest_available_<dest_sync>();
                }
                topk_xl_halves_flow(math_format);
                if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                {
                    _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }

    topk_xl_scrub_dest();
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res = params.buffer_Res;
#endif
    const std::uint32_t pack_src_format = formats.pack_src;
    const std::uint32_t pack_dst_format = formats.pack_dst; // UInt32: raw 32-bit words.

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            pack_src_format, pack_dst_format, 16 * 16 * 4 /* tile_size */, FACE_R_DIM, TILE_C_DIM, TILE_NUM_FACES);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(pack_dst_format, FACE_R_DIM, TILE_C_DIM, TILE_NUM_FACES);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();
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
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                if constexpr (sync_with_math)
                {
                    _llk_packer_wait_for_math_done_();
                }
                for (std::uint32_t t = 0; t < RESULT_TILES; t++)
                {
                    _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(t, L1_ADDRESS(buffer_Res[t]));
                }
                if constexpr (sync_with_math)
                {
                    _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_PACK
