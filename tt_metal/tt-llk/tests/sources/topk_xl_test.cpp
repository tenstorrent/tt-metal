// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// SFPU topk_xl test: bitonic sort / merge / rebuild top-K for K = 512, 1024, 2048.
// Wormhole has no topk_xl copy LLKs, so there a stock 32-bit unpack to Dest stands in for the copy
// (STOCK_DEST_FILL below) and the copy-only mode is Blackhole-only.
//
// This test covers every LLK referenced by the Metal topk_xl headers
// (llk_api/experimental/llk_{unpack_A,math}_topk_xl_copy_api.h and
// llk_math_eltwise_unary_sfpu_topk_xl.h), which wrap the llk_lib entry points:
//   * ckernel::_llk_unpack_topk_xl_copy_init_ / _llk_unpack_topk_xl_copy_
//   * ckernel::_llk_math_topk_xl_copy_init_ / _llk_math_topk_xl_copy_
//   * ckernel::sfpu::_topk_xl_init_ / _topk_xl_local_sort_ /
//     _topk_xl_local_sort_generic_ / _topk_xl_merge_ / _topk_xl_rebuild_ /
//     _topk_xl_rebuild_columns_ /
//     _topk_xl_add_lsb_indices_(_init_) /
//     _topk_xl_separate_indices_row_major_(_init_static_ / _reinit_ /
//     _advance_chunk_base_) / _topk_xl_separate_indices_(_init_) /
//     _topk_xl_remove_msb_values_(_init_) / topk_mop_config /
//     topk_reinit_unfused_rebuild_after_copy
//
// The shared core is copy_sort (copy -> add_lsb_indices -> init(fused) ->
// local_sort); TOPK_XL_INDEX_OP picks the terminal index step. Op 0 mirrors the
// topk_large_indices compute kernel
// (ttnn/.../topk_large_indices/device/kernels/compute.cpp); ops 1 and 2 cover the
// two LLKs that the op does not use.
//
// Fused word: bf16 value (bits 31:16) | u16 index (bits 15:0). Dest is fp32,
// full sync; K=2048 fills tiles 0-7. The copy-only mode also runs with a 16-bit Dest.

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

// Shared compile-time derived constants:
//   TOPK_XL_K:             512 | 1024 | 2048
//   TOPK_XL_NUM_CHUNKS:    number of K-element windows per row (row-major only)
//   TOPK_XL_TAIL_ELEMENTS: valid element count of the last chunk (1 .. K)
//   TOPK_XL_NUM_ROWS:      number of independent top-K problems
//   TOPK_XL_INDEX_OP:      terminal index step:
//     0 row-major   separate_indices_row_major per chunk, then merge/rebuild the
//                   chunks into slot0 -> value region + row-major u32 index region
//     1 separate    generic separate_indices<group_id> -> value region [value|0]
//                   plus index region [group_id<<shift | raw], raw being the
//                   add_lsb tile coordinate, undecoded. Single chunk.
//     2 remove_msb  zero the bf16 value half in place -> [0|raw], the fused region
//                   only. Issued from PACK, where the compute API puts it. Single
//                   chunk.
//   TOPK_XL_GROUP_ID / TOPK_XL_GROUP_SHIFT : generic separate_indices params
//   TOPK_XL_CORE_ID:         add_lsb_indices core_id, index bits [15:11] (0 .. 31)
//   TOPK_XL_ASCENDING:       rebuild direction (false descending, true ascending),
//                            or, for the single-chunk terminal index ops that never
//                            rebuild, the local-sort direction; fused end-to-end rows
//                            rebuild only their last chunk in it
//   TOPK_XL_FUSED_REDUCE:    false unfused merge/rebuild (op path), true fused
//   TOPK_XL_CHUNK_BASE_MODE: three ways to init chunk_base:
//                            0 init_static<hi,lo> | 1 init_upper<hi>(lo) | 2 init(runtime)
//   TOPK_XL_CHUNK_BASE:      starting chunk_base (must be a multiple of K)
//   TOPK_XL_SORT_MODE:       which local-sort entry point copy_sort calls:
//     0 dispatch    _topk_xl_local_sort_, K=2048 through its fast path
//     1 generic     _topk_xl_local_sort_generic_ direct, K=512 | 1024
//     2 early_exit  the same, stopping after the per-column len-64 builds so each
//                   64-element column ends up sorted on its own. K=1024 | 2048,
//                   single chunk, no merge.
//     3 columns     the topk_large_indices column body: early_exit sorts, and after
//                   each fused merge the column rebuild, so every 64-element column
//                   keeps its own top 64. K=1024, two or more chunks, fused region only.
//   TOPK_XL_LSB_ROW_MAJOR:   add_lsb_indices numbering: false stamps a tile coordinate
//                            to decode, true the element's chunk offset directly. Only
//                            the raw-coordinate index ops (1, 2) read it back;
//                            separate_indices_row_major decodes the coordinate one.
//   TOPK_XL_REINIT_AFTER_COPY: reach each merge stage through the post-copy reinit
//                            entry points instead of a full topk_xl_init
//   TOPK_XL_COPY_ONLY:       (define) run only the topk_xl copy pair (unpack + math datacopy) and
//                            pack every copied chunk, so the copy has its own perf number.
//                            Each chunk is one Dest section; the copy inits run in INIT.
//   TOPK_XL_CHECK_COPY_HANDOFF: (define) hold back the padding sources of each partial 32-bit tile
//                            and assert that math has not finished issuing the tile's copy

constexpr std::uint32_t ELEMENTS_PER_TILE = ckernel::TILE_R_DIM * ckernel::TILE_C_DIM;
constexpr std::uint32_t TILES_PER_SEQ     = (TOPK_XL_K + ELEMENTS_PER_TILE - 1) / ELEMENTS_PER_TILE;

constexpr bool INDEX_OP_ROW_MAJOR  = (TOPK_XL_INDEX_OP == 0);
constexpr bool INDEX_OP_SEPARATE   = (TOPK_XL_INDEX_OP == 1);
constexpr bool INDEX_OP_REMOVE_MSB = (TOPK_XL_INDEX_OP == 2);

constexpr bool SORT_MODE_GENERIC    = (TOPK_XL_SORT_MODE == 1);
constexpr bool SORT_MODE_EARLY_EXIT = (TOPK_XL_SORT_MODE == 2);
constexpr bool SORT_MODE_COLUMNS    = (TOPK_XL_SORT_MODE == 3);

constexpr bool FUSED_REDUCE = TOPK_XL_FUSED_REDUCE;
#ifdef TOPK_XL_COPY_ONLY
constexpr bool COPY_ONLY = true;
#else
constexpr bool COPY_ONLY = false;
#endif
// Fused END-TO-END (the topk_large_indices wide-row family): runtime chunk-id
// stamp in index bits [15:11], fused merge/rebuild, one row-major GLOBAL split
// at the end (plain, or with a segment base for segmented fusion). The row's
// chunks are stamped from TOPK_XL_FIRST_CHUNK, as a row that starts mid-block.
constexpr bool FUSED_E2E = TOPK_XL_FUSED_E2E;
static_assert(TOPK_XL_FIRST_CHUNK == 0 || FUSED_E2E, "TOPK_XL_FIRST_CHUNK offsets the fused end-to-end stamps only");
static_assert(!FUSED_E2E || (TOPK_XL_FIRST_CHUNK < 32 && TOPK_XL_NUM_CHUNKS <= 32 - TOPK_XL_FIRST_CHUNK), "the chunk id stamp holds 32 chunks");

// The copy-only mode has no SFPU stage, so every knob below the copy is left at its default.
static_assert(
    !COPY_ONLY || (INDEX_OP_ROW_MAJOR && TOPK_XL_SORT_MODE == 0 && !FUSED_REDUCE && !FUSED_E2E && !TOPK_XL_REINIT_AFTER_COPY),
    "the copy-only mode runs no sort, merge or index step");
// Only the copy-only mode fits a 16-bit Dest: every other step works on 32-bit fused words.
static_assert(COPY_ONLY || is_fp32_dest_acc_en, "the sort, merge and index steps need a 32-bit Dest");

#ifdef ARCH_BLACKHOLE
constexpr bool STOCK_DEST_FILL = false;
#else
// The stock copy reads every lane from L1, so the stimulus carries the -inf padding the topk_xl copy writes.
constexpr bool STOCK_DEST_FILL = true;
#endif
static_assert(!STOCK_DEST_FILL || (unpack_to_dest && !COPY_ONLY), "the stock Dest fill is a 32-bit unpack to Dest of a sort input");

// remove_msb is the one entry that does not reach Dest through _llk_math_eltwise_unary_sfpu_params_, so on Wormhole
// its sequence sits past tile 0 to check that dst_index is a tile index. Blackhole stays at tile 0: its Metal wrapper
// adds dst_index as a row offset.
constexpr std::uint32_t SLOT0 = (STOCK_DEST_FILL && INDEX_OP_REMOVE_MSB) ? TILES_PER_SEQ : 0;

// The early-exit column sort is the one sort the compute API does not pair with a
// dummy SrcB valid: it returns before anything consumes the operand.
constexpr bool LOCAL_SORT_NEEDS_SRCB = !SORT_MODE_EARLY_EXIT && !SORT_MODE_COLUMNS && !COPY_ONLY;
// Every merge after the first chunk takes a dummy SrcB valid for its rebuild.
constexpr bool MERGE_NEEDS_SRCB = !SORT_MODE_COLUMNS && !COPY_ONLY;

// copy_sort_rt hard-codes the dispatch sort, so TOPK_XL_SORT_MODE reaches copy_sort
// only. Under fused-e2e a non-default mode would compile and then be ignored: Generic
// silently runs the dispatch sort, and early exit also drops the SrcB dummy valid on
// UNPACK (below) that the dispatch sort it actually runs still waits for, so MATH hangs.
static_assert(TOPK_XL_SORT_MODE == 0 || !FUSED_E2E, "TOPK_XL_SORT_MODE has no effect on the fused-e2e path: copy_sort_rt always calls the dispatch sort");
// The early-exit sort leaves each column sorted on its own, so nothing may merge or
// rebuild over it: no second chunk, neither fused reduction, and not the row-major op
// path, whose lone-chunk rebuild would permute the partial order into a bogus one.
static_assert(
    !SORT_MODE_EARLY_EXIT || (TOPK_XL_NUM_CHUNKS == 1 && !FUSED_REDUCE && !INDEX_OP_ROW_MAJOR),
    "the early-exit sort leaves a partial order, so nothing may merge or rebuild over it");
static_assert(
    !SORT_MODE_COLUMNS || (TOPK_XL_K == 1024 && TOPK_XL_NUM_CHUNKS >= 2 && !FUSED_REDUCE && !FUSED_E2E && !TOPK_XL_LSB_ROW_MAJOR),
    "the column body sorts the 64 row columns of one K=1024 tile and needs a second chunk to merge");
// Op 0 is the only index op that decodes the tile-coordinate numbering. It is also the
// ignored default under the fused branches, which reach their own terminal split, so
// exclude those before rejecting the combination.
static_assert(!TOPK_XL_LSB_ROW_MAJOR || !INDEX_OP_ROW_MAJOR || FUSED_REDUCE, "separate_indices_row_major decodes the coordinate add_lsb numbering");

// Second merge operand. `_topk_xl_merge_` reads it at a fixed distance from the
// first: 64 dest units (one tile) per sequence-tile when fused, 128 (value +
// index region) when unfused, so the slot stride follows the mode.
constexpr std::uint32_t SLOT1 = (FUSED_REDUCE || FUSED_E2E || SORT_MODE_COLUMNS) ? TILES_PER_SEQ : (2 * TILES_PER_SEQ);

// A lone chunk has nothing to merge with, but the row-major path still rebuilds it;
// the fused path merges/rebuilds only when there is a second operand.
// Both TRISCs use this: MATH issues the rebuild, UNPACK the SrcB dummy valid feeding it.
// Fused variants leave TOPK_XL_INDEX_OP at its 0 default and ignore it, hence the !FUSED_REDUCE.
constexpr bool REBUILD_LONE_CHUNK = !FUSED_REDUCE && !FUSED_E2E && !COPY_ONLY && INDEX_OP_ROW_MAJOR && TOPK_XL_NUM_CHUNKS == 1;

constexpr std::uint32_t CHUNK_BASE_HI16 = (TOPK_XL_CHUNK_BASE >> 16) & 0xFFFF;
constexpr std::uint32_t CHUNK_BASE_LO16 = TOPK_XL_CHUNK_BASE & 0xFFFF;

// Active element count of chunk `c` (last chunk is the tail).
inline constexpr std::uint32_t chunk_active_elements(std::uint32_t c)
{
    return (c == TOPK_XL_NUM_CHUNKS - 1) ? TOPK_XL_TAIL_ELEMENTS : TOPK_XL_K;
}

inline constexpr std::uint32_t tile_active_elements(std::uint32_t active, std::uint32_t t)
{
    return (t == 0) ? ((active < ELEMENTS_PER_TILE) ? active : ELEMENTS_PER_TILE) : ((active > ELEMENTS_PER_TILE) ? (active - ELEMENTS_PER_TILE) : 0);
}

#ifdef TOPK_XL_CHECK_COPY_HANDOFF
// Only the copy-only main loop on math posts the semaphore, and only a 32-bit input is unpacked to Dest.
static_assert(
    COPY_ONLY && unpack_to_dest && PERF_RUN_TYPE == PerfRunType::L1_TO_L1, "the hand-off check needs a 32-bit copy-only run with all threads unmocked");

// Math posts it after the copy of each tile the hand-off check covers. Nothing else uses it in the copy-only mode.
constexpr std::uint8_t COPY_RETURNED_SEM = ckernel::semaphore::FPU_SFPU;

// How long the unpacker holds back a tile's padding sources. If math reached the hand-off later than this, the check would
// pass without testing the order. On Blackhole 50 cycles are enough for the K=512 case; the rest is margin.
constexpr std::uint32_t HANDOFF_SETTLE_CYCLES = 20000;

inline constexpr bool copy_pads_before_unpack_to_dest(std::uint32_t elements_this_tile)
{
    return elements_this_tile != 0 && elements_this_tile < ELEMENTS_PER_TILE;
}
#endif

// Global index of input tile `t` of chunk `c` in row `r`.
inline constexpr std::uint32_t input_tile_index(std::uint32_t r, std::uint32_t c, std::uint32_t t)
{
    return ((r * TOPK_XL_NUM_CHUNKS + c) * TILES_PER_SEQ) + t;
}

#ifdef LLK_TRISC_UNPACK

#ifdef ARCH_BLACKHOLE
#include "experimental/llk_unpack_A_topk_xl_copy.h"
#else
#include "llk_unpack_A.h"
#endif
#include "llk_assert.h"
#include "llk_unpack_common.h"

inline void unpack_copy_init(std::uint32_t src_format, std::uint32_t dst_format)
{
#ifdef ARCH_BLACKHOLE
    ckernel::_llk_unpack_topk_xl_copy_init_(src_format, dst_format);
#else
    _llk_unpack_A_init_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(
        0 /* transpose_of_faces */, 0 /* within_face_16x16_transpose */, ckernel::DEFAULT_TENSOR_SHAPE, src_format, dst_format);
#endif
}

// Replicates llk_unpack_topk_xl_copy_one_tile_unpack() from the metal API wrapper:
// program the partial-tile element count then run the TopK-XL copy MOP for one tile.
// The stock fill unpacks the whole tile, padding included.
inline void unpack_copy_one_tile(
    std::uint32_t l1_tile_address, std::uint32_t src_format, std::uint32_t dst_format, [[maybe_unused]] std::uint32_t elements_this_tile)
{
#ifdef ARCH_BLACKHOLE
    const std::uint32_t adc_count = (elements_this_tile == 0) ? (ELEMENTS_PER_TILE - 1) : (elements_this_tile - 1);
    TT_SETADCXX(p_setadc::UNP_A, adc_count, 0x0);
#ifdef TOPK_XL_CHECK_COPY_HANDOFF
    // Math can't pad this tile until the unpacker supplies the sources below. If its copy has already returned, it sent the
    // Dest address without waiting for the padding.
    const bool check_handoff = copy_pads_before_unpack_to_dest(elements_this_tile);
    if (check_handoff)
    {
        ckernel::wait(HANDOFF_SETTLE_CYCLES);
        LLK_ASSERT(ckernel::semaphore_read(COPY_RETURNED_SEM) == 0, "math finished the copy before the padding was written");
    }
#endif
    ckernel::_llk_unpack_topk_xl_copy_(l1_tile_address, src_format, dst_format, elements_this_tile);
#ifdef TOPK_XL_CHECK_COPY_HANDOFF
    if (check_handoff)
    {
        while (ckernel::semaphore_read(COPY_RETURNED_SEM) == 0)
        {
        }
        ckernel::semaphore_get(COPY_RETURNED_SEM);
    }
#endif
#else
    _llk_unpack_A_<BroadcastType::NONE, false /* acc_to_dest */, EltwiseBinaryReuseDestType::NONE, unpack_to_dest>(l1_tile_address, src_format, dst_format);
#endif
}

// Replicates topk_xl_copy_tile<K>() unpack half: 1 tile for K<=1024, 2 tiles for K=2048.
// Marked noinline to ensure K=2048 stays under the TRISC code budget. Emitting one body
// per call site becomes problematic because of loop unrolling.
__attribute__((noinline)) void unpack_copy_tile(const Operand& buffer_A, std::uint32_t r, std::uint32_t c, std::uint32_t src_format, std::uint32_t dst_format)
{
    const std::uint32_t active = chunk_active_elements(c);
    for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
    {
        unpack_copy_one_tile(L1_ADDRESS(buffer_A[input_tile_index(r, c, t)]), src_format, dst_format, tile_active_elements(active, t));
    }
    if constexpr (!STOCK_DEST_FILL)
    {
        // Restore the unpacker element count to a full face row (mirrors the trailing
        // TTI_SETADCXX in topk_xl_copy_tile()).
        TTI_SETADCXX(p_setadc::UNP_A, FACE_R_DIM * FACE_C_DIM - 1, 0x0);
    }
}

inline void topk_xl_perf_unpack_mock(std::uint32_t elements)
{
    if constexpr (unpack_to_dest)
    {
        if (elements == 0)
        {
            _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
            return;
        }
        // Padding sources first: math sends the tile address only after the padding has used them.
        if (elements < ELEMENTS_PER_TILE)
        {
            _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
        }
        _perf_unpack_to_dest_handshakes();
    }
    else
    {
        _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_A         = params.buffer_A;
#endif
    const std::uint32_t src_format = formats.unpack_A_src;
    const std::uint32_t dst_format = formats.unpack_A_dst;

    {
        START_PERF_MEASURE("INIT")
        _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
            src_format, src_format, dst_format, dst_format, ckernel::DEFAULT_TENSOR_SHAPE, ckernel::DEFAULT_TENSOR_SHAPE);
        unpack_copy_init(src_format, dst_format);
#ifdef TOPK_XL_CHECK_COPY_HANDOFF
        // Wait until math has reset COPY_RETURNED_SEM, so the check can't read a count an earlier kernel left behind.
        [[maybe_unused]] const std::uint32_t reset_done = ckernel::mailbox_read(ckernel::ThreadId::MathThreadId);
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
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t r = 0; r < TOPK_XL_NUM_ROWS; r++)
                {
                    for (std::uint32_t c = 0; c < TOPK_XL_NUM_CHUNKS; c++)
                    {
                        const std::uint32_t active = chunk_active_elements(c);
                        for (std::uint32_t t = 0; t < TILES_PER_SEQ; ++t)
                        {
                            topk_xl_perf_unpack_mock(tile_active_elements(active, t));
                        }
                        if constexpr (LOCAL_SORT_NEEDS_SRCB)
                        {
                            _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
                        }
                        if (c > 0 && MERGE_NEEDS_SRCB)
                        {
                            _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
                        }
                    }
                    if constexpr (REBUILD_LONE_CHUNK)
                    {
                        _perf_unpack_stream_set_valid<true, true, PERF_RUN_TYPE>(1);
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t r = 0; r < TOPK_XL_NUM_ROWS; r++)
                {
                    for (std::uint32_t c = 0; c < TOPK_XL_NUM_CHUNKS; c++)
                    {
                        unpack_copy_tile(buffer_A, r, c, src_format, dst_format); // chunk 0 -> slot0, the rest -> slot1
                        if constexpr (LOCAL_SORT_NEEDS_SRCB)
                        {
                            _llk_unpack_set_srcb_dummy_valid_(); // local_sort
                        }
                        if (c > 0 && MERGE_NEEDS_SRCB)
                        {
                            _llk_unpack_set_srcb_dummy_valid_(); // rebuild(slot0)
                        }
                    }
                    if constexpr (REBUILD_LONE_CHUNK)
                    {
                        _llk_unpack_set_srcb_dummy_valid_();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

// TRISC1 code region overflows by well over 4K under the default -O3.
#pragma GCC optimize("O2")

#ifdef ARCH_BLACKHOLE
#include "experimental/llk_math_eltwise_unary_datacopy_topk_xl_copy.h"
#endif
#include "llk_lib_math_wrappers.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "llk_math_eltwise_unary_sfpu_params.h"
#include "llk_sfpu/ckernel_sfpu_fill.h"
#include "sfpu/experimental/ckernel_sfpu_topk_xl.h"
#include "topk_xl_scrub_dest.h"

using namespace ckernel;

inline void math_copy_init(std::uint32_t dst_format)
{
#ifdef ARCH_BLACKHOLE
    ckernel::_llk_math_topk_xl_copy_init_(dst_format);
#else
    _llk_math_eltwise_unary_datacopy_init_wrapper_<DataCopyType::A2D, is_fp32_dest_acc_en, BroadcastType::NONE, false /* is_int_fpu_en */, PackMode::Default>(
        ckernel::DEFAULT_TENSOR_SHAPE, dst_format);
#endif
}

inline void math_copy_tile(std::uint32_t dst_index, std::uint32_t dst_format, [[maybe_unused]] std::uint32_t elements_this_tile)
{
#ifdef ARCH_BLACKHOLE
    ckernel::_llk_math_topk_xl_copy_(dst_index, dst_format, elements_this_tile);
#else
    _llk_math_eltwise_unary_datacopy_<DataCopyType::A2D, dest_sync, is_fp32_dest_acc_en, BroadcastType::NONE, unpack_to_dest>(
        dst_index, dst_format, dst_format, ckernel::DEFAULT_TENSOR_SHAPE);
#endif
}

template <std::uint32_t K, bool fused>
inline void topk_xl_init()
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_init_<K, fused>();
}

template <std::uint32_t K>
inline void topk_xl_local_sort(std::uint32_t dst_index, bool ascending)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_local_sort_<K>, dst_index, VectorMode::RC_custom, dst_index, ascending);
}

template <std::uint32_t K, bool early_exit_K64>
inline void topk_xl_local_sort_generic(std::uint32_t dst_index, bool ascending)
{
    _llk_math_eltwise_unary_sfpu_params_(
        ckernel::sfpu::_topk_xl_local_sort_generic_<K, early_exit_K64>, dst_index, VectorMode::RC_custom, dst_index, ascending);
}

// The two post-copy reinit entry points, verbatim from the Metal wrappers
// llk_math_eltwise_unary_sfpu_topk_xl_reinit_{mop,unfused_rebuild}_after_copy.
template <bool fused>
inline void topk_xl_reinit_mop_after_copy()
{
    ckernel::sfpu::topk_mop_config<fused>();
}

inline void topk_xl_reinit_unfused_rebuild_after_copy()
{
    ckernel::sfpu::topk_reinit_unfused_rebuild_after_copy();
}

template <std::uint32_t K, bool fused>
inline void topk_xl_merge(std::uint32_t dst_index)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_merge_<K, fused>, dst_index, VectorMode::RC_custom, dst_index);
}

template <std::uint32_t K, bool fused>
inline void topk_xl_rebuild(std::uint32_t dst_index, bool ascending)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_rebuild_<K, fused>, dst_index, VectorMode::RC_custom, dst_index, ascending);
}

template <std::uint32_t K>
inline void topk_xl_rebuild_columns(std::uint32_t dst_index, bool ascending)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_rebuild_columns_<K>, dst_index, VectorMode::RC_custom, dst_index, ascending);
}

inline void topk_xl_add_lsb_indices_init()
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_add_lsb_indices_init_();
}

template <std::uint32_t K, std::uint32_t core_id, bool row_major>
inline void topk_xl_add_lsb_indices(std::uint32_t dst_index)
{
    static_assert(core_id < 32, "core_id occupies index bits [15:11]");
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_add_lsb_indices_<K, core_id, row_major>, dst_index, VectorMode::RC_custom);
}

// --- Row-major index split (topk_large_indices op path) ---
template <std::uint32_t chunk_base_upper16, std::uint32_t chunk_base_lower16>
inline void topk_xl_separate_indices_row_major_init_static()
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_separate_indices_row_major_init_static_<chunk_base_upper16, chunk_base_lower16>();
}

// Same chunk_base latch, runtime value. The flavor a caller uses when the base
// is only known at runtime.
inline void topk_xl_separate_indices_row_major_init(std::uint32_t chunk_base)
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_separate_indices_row_major_init_(chunk_base);
}

// Hybrid flavor: high half static, low half runtime.
template <std::uint32_t chunk_base_upper16>
inline void topk_xl_separate_indices_row_major_init_upper(std::uint32_t chunk_base_low16)
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_separate_indices_row_major_init_upper_<chunk_base_upper16>(chunk_base_low16);
}

inline void topk_xl_separate_indices_row_major_reinit()
{
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::sfpu::_topk_xl_separate_indices_row_major_reinit_();
}

template <std::uint32_t K>
inline void topk_xl_separate_indices_row_major(std::uint32_t dst_index)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_separate_indices_row_major_<K>, dst_index, VectorMode::RC_custom);
}

template <std::uint32_t K>
inline void topk_xl_separate_indices_row_major_advance_chunk_base()
{
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    ckernel::sfpu::_topk_xl_separate_indices_row_major_advance_chunk_base_<K>();
}

// Generic separate_indices (keeps the tile coordinate and prepends group_id).
inline void topk_xl_separate_indices_init(std::uint32_t group_id_bit_shift)
{
    _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
    ckernel::sfpu::_topk_xl_separate_indices_init_(group_id_bit_shift);
}

template <std::uint32_t K, std::uint32_t group_id>
inline void topk_xl_separate_indices(std::uint32_t dst_index)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_separate_indices_<K, group_id>, dst_index, VectorMode::RC_custom);
}

// Shared core: copy the chunk into `slot`, stamp indices, fused local-sort.
// Marked noinline to avoid overflowing the code region.
template <std::uint32_t K>
__attribute__((noinline)) void copy_sort(std::uint32_t slot, std::uint32_t active_elements, bool ascending, std::uint32_t dst_format)
{
    math_copy_init(dst_format);
    for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
    {
        math_copy_tile(slot + t, dst_format, tile_active_elements(active_elements, t));
    }

    topk_xl_add_lsb_indices_init();
    topk_xl_add_lsb_indices<K, TOPK_XL_CORE_ID, TOPK_XL_LSB_ROW_MAJOR>(slot);

    topk_xl_init<K, true>();
    if constexpr (SORT_MODE_EARLY_EXIT || SORT_MODE_COLUMNS)
    {
        topk_xl_local_sort_generic<K, true /* early_exit_K64 */>(slot, ascending);
    }
    else if constexpr (SORT_MODE_GENERIC)
    {
        topk_xl_local_sort_generic<K, false /* early_exit_K64 */>(slot, ascending);
    }
    else
    {
        topk_xl_local_sort<K>(slot, ascending);
    }
}

// Fused-e2e variant of copy_sort: the chunk id is stamped at RUNTIME into
// index bits [15:11] (the topk_large_indices compute kernels' path).
template <std::uint32_t K>
__attribute__((noinline)) void copy_sort_rt(std::uint32_t slot, std::uint32_t active_elements, bool ascending, std::uint32_t chunk_id, std::uint32_t dst_format)
{
    math_copy_init(dst_format);
    for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
    {
        math_copy_tile(slot + t, dst_format, tile_active_elements(active_elements, t));
    }

    topk_xl_add_lsb_indices_init();
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_add_lsb_indices_rt_<K>, slot, VectorMode::RC_custom, chunk_id);

    topk_xl_init<K, true>();
    topk_xl_local_sort<K>(slot, ascending);
}

inline void topk_xl_separate_indices_row_major_global_init()
{
    ckernel::sfpu::_topk_xl_separate_indices_row_major_global_init_();
}

template <std::uint32_t K>
inline void topk_xl_separate_indices_row_major_global(std::uint32_t dst_index)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_separate_indices_row_major_global_<K>, dst_index, VectorMode::RC_custom);
}

template <std::uint32_t K>
inline void topk_xl_separate_indices_row_major_global_base(std::uint32_t dst_index, std::uint32_t seg_base)
{
    _llk_math_eltwise_unary_sfpu_params_(ckernel::sfpu::_topk_xl_separate_indices_row_major_global_base_<K>, dst_index, VectorMode::RC_custom, seg_base);
}

// Row-major process_chunk: copy_sort then split into unfused values + row-major
// uint32 indices, ready for the merge tree.
template <std::uint32_t K>
__attribute__((noinline)) void process_chunk_math(std::uint32_t slot, std::uint32_t active_elements, bool ascending, std::uint32_t dst_format)
{
    copy_sort<K>(slot, active_elements, ascending, dst_format);
    topk_xl_separate_indices_row_major_reinit();
    topk_xl_separate_indices_row_major<K>(slot);
    topk_xl_separate_indices_row_major_advance_chunk_base<K>();
}

// Put the math thread in the state a merge stage sees on the tt-blaze recv path, where
// the operand arrives by copy so the copy init is the last thing to touch the config.
// The init is what rewrites ADDR_MOD_0/3 and reprograms the MOP Expander for datacopy,
// so issuing it alone reproduces that state without an operand to copy.
//
// The unfused reinit restores ADDR_MOD_2/3 and the MOP only, and add_lsb_indices_init
// left ADDR_MOD_4/6 on its own values, hence the full unfused init first.
template <std::uint32_t K, bool fused>
inline void topk_xl_reinit_after_copy(std::uint32_t dst_format)
{
    if constexpr (!fused)
    {
        topk_xl_init<K, false /* fused */>();
    }
    math_copy_init(dst_format);
    if constexpr (fused)
    {
        topk_xl_reinit_mop_after_copy<fused>();
    }
    else
    {
        topk_xl_reinit_unfused_rebuild_after_copy();
    }
}

// Init + (optional) merge of slot1 into slot0 + rebuild, in either fused mode.
// `fused` selects the whole merge/rebuild code family: operand distance, MOP body
// length and iteration count all differ (see topk_mop_config / _topk_xl_merge_).
// `_topk_xl_merge_` always keeps the max half, so TOPK_XL_ASCENDING changes only
// the order the surviving top-K is rebuilt into, not which elements survive.
// Under TOPK_XL_REINIT_AFTER_COPY the stage is reached through topk_xl_reinit_after_copy
// instead of a full init, which is why `dst_format` is needed: the copy init it replays
// takes it.
template <std::uint32_t K, bool fused>
__attribute__((noinline)) void merge_and_rebuild(bool do_merge, std::uint32_t dst_format, bool ascending = TOPK_XL_ASCENDING)
{
    if constexpr (TOPK_XL_REINIT_AFTER_COPY)
    {
        topk_xl_reinit_after_copy<K, fused>(dst_format);
    }
    else
    {
        topk_xl_init<K, fused>();
    }
    if (do_merge)
    {
        topk_xl_merge<K, fused>(SLOT0);
    }
    topk_xl_rebuild<K, fused>(SLOT0, ascending);
}

// Save the starting chunk_base through the requested init flavor.
// All three save into LREG12, but the value is split differently.
inline void topk_xl_chunk_base_init()
{
    if constexpr (TOPK_XL_CHUNK_BASE_MODE == 0)
    {
        topk_xl_separate_indices_row_major_init_static<CHUNK_BASE_HI16, CHUNK_BASE_LO16>();
    }
    else if constexpr (TOPK_XL_CHUNK_BASE_MODE == 1)
    {
        topk_xl_separate_indices_row_major_init_upper<CHUNK_BASE_HI16>(CHUNK_BASE_LO16);
    }
    else
    {
        topk_xl_separate_indices_row_major_init(TOPK_XL_CHUNK_BASE);
    }
}

inline void topk_xl_perf_math_drain_copy(std::uint32_t elements, std::uint32_t dst_tile)
{
    if constexpr (unpack_to_dest)
    {
        if (elements == 0)
        {
            _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
            return;
        }

        if (elements < ELEMENTS_PER_TILE)
        {
            _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
        }
        math_unpack_to_dest_math_ready();
        math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::DestReg>(dst_tile);
        math::math_unpack_to_dest_tile_ready();
    }
    else
    {
        _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
    }
}

inline void topk_xl_perf_math_drain(std::uint32_t loop_factor)
{
    for (std::uint32_t loop = 0; loop < loop_factor; ++loop)
    {
        for (std::uint32_t r = 0; r < TOPK_XL_NUM_ROWS; ++r)
        {
            for (std::uint32_t c = 0; c < TOPK_XL_NUM_CHUNKS; ++c)
            {
                const std::uint32_t active = chunk_active_elements(c);
                for (std::uint32_t t = 0; t < TILES_PER_SEQ; ++t)
                {
                    topk_xl_perf_math_drain_copy(tile_active_elements(active, t), (COPY_ONLY ? SLOT0 : SLOT1) + t);
                }
                if constexpr (LOCAL_SORT_NEEDS_SRCB)
                {
                    _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
                }
                if (c > 0 && MERGE_NEEDS_SRCB)
                {
                    _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
                }
            }
            if constexpr (REBUILD_LONE_CHUNK)
            {
                _perf_math_stream_clear_valid<true, true, PERF_RUN_TYPE>(1);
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
#endif
    const std::uint32_t math_format = formats.math;

    {
        START_PERF_MEASURE("INIT")
        _llk_math_pack_sync_init_<dest_sync, is_fp32_dest_acc_en>();
        _llk_math_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        if constexpr (COPY_ONLY)
        {
            // Nothing else reprograms the copy MOP, so the init runs once, as the
            // unpack side's does. The copy writes every lane (inactive ones as -inf),
            // so it needs no Dest scrub here; the exit scrub still runs.
            math_copy_init(math_format);
#ifdef TOPK_XL_CHECK_COPY_HANDOFF
            // Math does the reset because it also posts: a reset on unpack could erase an early post.
            ckernel::t6_semaphore_init(COPY_RETURNED_SEM, 0 /*min_value*/, ckernel::semaphore::SEMAPHORE_MAX_VALUE /*max_value*/);
            ckernel::tensix_sync();
            ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, 0 /*data*/);
#endif
        }
        else
        {
            topk_xl_scrub_dest();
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
            topk_xl_perf_math_drain(LOOP_FACTOR);
        }
        else if constexpr (COPY_ONLY)
        {
            // One Dest section per chunk: copy its tiles into SLOT0 and hand them to PACK.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t r = 0; r < TOPK_XL_NUM_ROWS; r++)
                {
                    for (std::uint32_t c = 0; c < TOPK_XL_NUM_CHUNKS; c++)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_math_wait_for_dest_available_<dest_sync>();
                        }
                        const std::uint32_t active = chunk_active_elements(c);
                        for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
                        {
                            math_copy_tile(SLOT0 + t, math_format, tile_active_elements(active, t));
#ifdef TOPK_XL_CHECK_COPY_HANDOFF
                            if (copy_pads_before_unpack_to_dest(tile_active_elements(active, t)))
                            {
                                ckernel::semaphore_post(COPY_RETURNED_SEM);
                            }
#endif
                        }
                        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                        {
                            _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                        }
                    }
                }
            }
        }
        else
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; loop++)
            {
                for (std::uint32_t r = 0; r < TOPK_XL_NUM_ROWS; r++)
                {
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_wait_for_dest_available_<dest_sync>();
                    }

                    if constexpr (SORT_MODE_COLUMNS)
                    {
                        // Descending columns merge with ascending ones, so every merged column is bitonic.
                        copy_sort<TOPK_XL_K>(SLOT0, chunk_active_elements(0), false /* ascending */, math_format);
                        for (std::uint32_t c = 1; c < TOPK_XL_NUM_CHUNKS; c++)
                        {
                            copy_sort<TOPK_XL_K>(SLOT1, chunk_active_elements(c), true /* ascending */, math_format);
                            topk_xl_merge<TOPK_XL_K, true /* fused */>(SLOT0);
                            topk_xl_rebuild_columns<TOPK_XL_K>(SLOT0, TOPK_XL_ASCENDING && c + 1 == TOPK_XL_NUM_CHUNKS);
                        }
                    }
                    else if constexpr (FUSED_E2E)
                    {
                        // Fused end-to-end: runtime chunk-id stamps, fused merge/rebuild,
                        // then ONE global split -- plain or with a segment base.
                        copy_sort_rt<TOPK_XL_K>(SLOT0, chunk_active_elements(0), false /* ascending */, TOPK_XL_FIRST_CHUNK, math_format);
                        for (std::uint32_t c = 1; c < TOPK_XL_NUM_CHUNKS; c++)
                        {
                            copy_sort_rt<TOPK_XL_K>(SLOT1, chunk_active_elements(c), true /* ascending */, TOPK_XL_FIRST_CHUNK + c, math_format);
                            merge_and_rebuild<TOPK_XL_K, true /* fused */>(true /* do_merge */, math_format, TOPK_XL_ASCENDING && c + 1 == TOPK_XL_NUM_CHUNKS);
                        }
                        topk_xl_separate_indices_row_major_global_init();
                        if constexpr (TOPK_XL_SEG_BASE != 0)
                        {
                            topk_xl_separate_indices_row_major_global_base<TOPK_XL_K>(SLOT0, TOPK_XL_SEG_BASE);
                        }
                        else
                        {
                            topk_xl_separate_indices_row_major_global<TOPK_XL_K>(SLOT0);
                        }
                    }
                    else if constexpr (FUSED_REDUCE)
                    {
                        // Fused reduction: chunks stay in the fused [value|index] form all the
                        // way through merge/rebuild, and the index split happens once at the end.
                        copy_sort<TOPK_XL_K>(SLOT0, chunk_active_elements(0), false /* ascending */, math_format);

                        for (std::uint32_t c = 1; c < TOPK_XL_NUM_CHUNKS; c++)
                        {
                            copy_sort<TOPK_XL_K>(SLOT1, chunk_active_elements(c), true /* ascending */, math_format);
                            merge_and_rebuild<TOPK_XL_K, true /* fused */>(true /* do_merge */, math_format);
                        }

                        topk_xl_separate_indices_init(TOPK_XL_GROUP_SHIFT);
                        topk_xl_separate_indices<TOPK_XL_K, TOPK_XL_GROUP_ID>(SLOT0);
                    }
                    else if constexpr (INDEX_OP_ROW_MAJOR)
                    {
                        topk_xl_chunk_base_init();

                        // chunk 0 -> slot0, local-sort descending.
                        process_chunk_math<TOPK_XL_K>(SLOT0, chunk_active_elements(0), false /* ascending */, math_format);

                        for (std::uint32_t c = 1; c < TOPK_XL_NUM_CHUNKS; c++)
                        {
                            // chunk c -> slot1, local-sort ascending, then merge into slot0.
                            process_chunk_math<TOPK_XL_K>(SLOT1, chunk_active_elements(c), true /* ascending */, math_format);
                            merge_and_rebuild<TOPK_XL_K, false /* fused */>(true /* do_merge */, math_format);
                        }
                        if constexpr (REBUILD_LONE_CHUNK)
                        {
                            merge_and_rebuild<TOPK_XL_K, false /* fused */>(false /* do_merge */, math_format);
                        }
                    }
                    else
                    {
                        // Single-chunk terminal ops: copy_sort, then the index step. For separate
                        // the split is here (MATH). For remove_msb the value-half zero runs on
                        // PACK (as the op does), so MATH just leaves the fused [value|index] in slot0.
                        // Nothing rebuilds here, so TOPK_XL_ASCENDING drives the local sort instead.
                        static_assert(INDEX_OP_ROW_MAJOR || TOPK_XL_NUM_CHUNKS == 1, "terminal index ops (INDEX_OP 1/2) are single-chunk only");
                        copy_sort<TOPK_XL_K>(SLOT0, chunk_active_elements(0), TOPK_XL_ASCENDING, math_format);

                        if constexpr (INDEX_OP_SEPARATE)
                        {
                            topk_xl_separate_indices_init(TOPK_XL_GROUP_SHIFT);
                            topk_xl_separate_indices<TOPK_XL_K, TOPK_XL_GROUP_ID>(SLOT0);
                        }
                    }

                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_math_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }

    if constexpr (!COPY_ONLY)
    {
        topk_xl_scrub_dest();
    }
    else if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
    {
        // The copy init left datacopy's address modes, so set up the SFPU's for the scrub.
        // PACK_ISOLATE skips it: MATH wrote no Dest there, and with no math-pack sync the
        // scrub would overlap PACK's TILE_LOOP and slow it (Dest port contention).
        _llk_math_eltwise_unary_sfpu_init_<SfpuType::unused>();
        topk_xl_scrub_dest();
    }
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "llk_lib_pack_wrappers.h"
#include "llk_pack_common.h"
#include "topk_xl_test_helpers.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res       = params.buffer_Res;
#endif
    const std::uint32_t pack_src_format = formats.pack_src;
    const std::uint32_t pack_dst_format = formats.pack_dst; // UInt32 raw 32-bit words; Float16_b for a 16-bit Dest copy.

    {
        START_PERF_MEASURE("INIT")
        _llk_pack_hw_configure_wrapper_<is_fp32_dest_acc_en, PackMode::Default>(
            pack_src_format, pack_dst_format, 16 * 16 * 4 /* tile_size */, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_init_wrapper_<PackMode::Default, false /* zero_output */>(pack_dst_format, ckernel::DEFAULT_TENSOR_SHAPE);
        _llk_pack_dest_init_<dest_sync, is_fp32_dest_acc_en>();

        if constexpr (INDEX_OP_REMOVE_MSB && !ckernel::sfpu::topk_xl_blaze_compat)
        {
            ckernel::sfpu::_topk_xl_remove_msb_values_init_();
        }
        PROFILER_SYNC();
    }

    // remove_msb: the in-place fused region [0|index] (TILES_PER_SEQ). Otherwise the
    // value region then the index region (2*TILES_PER_SEQ).
    constexpr bool FUSED_REGION_ONLY             = INDEX_OP_REMOVE_MSB || SORT_MODE_COLUMNS;
    constexpr std::uint32_t RESULT_TILES_PER_ROW = FUSED_REGION_ONLY ? TILES_PER_SEQ : (2 * TILES_PER_SEQ);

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
                for (std::uint32_t r = 0; r < TOPK_XL_NUM_ROWS; r++)
                {
                    if constexpr (COPY_ONLY)
                    {
                        // Each chunk's copy lands in buffer_Res at its input tile's (r,c,t) slot.
                        for (std::uint32_t c = 0; c < TOPK_XL_NUM_CHUNKS; c++)
                        {
                            if constexpr (sync_with_math)
                            {
                                _llk_packer_wait_for_math_done_();
                            }
                            for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
                            {
                                _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(
                                    SLOT0 + t, L1_ADDRESS(buffer_Res[input_tile_index(r, c, t)]));
                            }
                            if constexpr (sync_with_math)
                            {
                                _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                            }
                        }
                        continue;
                    }

                    if constexpr (sync_with_math)
                    {
                        _llk_packer_wait_for_math_done_();
                    }

                    if constexpr (INDEX_OP_REMOVE_MSB)
                    {
                        // Zero the value half on PACK, then pack the fused region as [0|index].
                        // Includes the trailing SFPU drain before the pack below.
                        ckernel::test::topk_xl_pack_remove_msb_values<TOPK_XL_K, dest_sync>(SLOT0);
                    }

                    std::uint32_t res = r * RESULT_TILES_PER_ROW;
                    // Value / fused region of slot0: Dest tiles [SLOT0 .. SLOT0 + TILES_PER_SEQ - 1].
                    for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
                    {
                        _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(SLOT0 + t, L1_ADDRESS(buffer_Res[res++]));
                    }
                    if constexpr (!FUSED_REGION_ONLY)
                    {
                        // Index region of slot0: Dest tiles [SLOT0 + TILES_PER_SEQ .. +2*TILES_PER_SEQ - 1].
                        for (std::uint32_t t = 0; t < TILES_PER_SEQ; t++)
                        {
                            _llk_pack_<dest_sync, is_fp32_dest_acc_en, ckernel::PackMode::Default>(SLOT0 + TILES_PER_SEQ + t, L1_ADDRESS(buffer_Res[res++]));
                        }
                    }

                    if constexpr (sync_with_math)
                    {
                        _llk_pack_dest_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_PACK
