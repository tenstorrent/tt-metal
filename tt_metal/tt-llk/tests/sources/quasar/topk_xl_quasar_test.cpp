// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Top-K XL on Quasar, driven through the metal LLK wrappers (llk_math_eltwise_unary_sfpu_topk_xl.h).
//
// Per row, each K-element chunk is copied (A2D datacopy of Float16_b into 32-bit Dest, low 16 bits zero), stamped
// with its indices and locally sorted; the chunks are then reduced into the survivor at Dest tile 0 and the row's
// result region is packed out as raw Int32 words. Template parameters come from TOPK_XL (and TOPK_XL_QUASAR).
//
// Flows, by TOPK_XL fields:
//   sort_mode == Columns  K = 1024: early-exit sorts, fused merge, column rebuild; packs the fused (key-encoded) tile.
//   fused_e2e             runtime chunk-id stamp, fused merge/rebuild, one row-major global split per 32-chunk
//                         segment. More than 32 chunks: each later segment builds at Dest tile 2 * tps, ends
//                         ascending, is split with seg_base = segment * 32 * K, and is merged unfused into the first.
//   fused_reduce          column-major stamp, fused merge/rebuild, then the generic separate_indices<group_id>.
//   index_op == RowMajor  classic: stamp, sort, row-major split per chunk, unfused merge/rebuild, mark -inf indices.
//   index_op == Separate / RemoveMsb, one chunk: stamp, sort in TOPK_XL_ASCENDING, generic split or value blanking.
//                         TOPK_XL_MOVE_SEGMENT (K = 2048) moves the sorted tiles 0-3 to 4-7 before the split.

#include <cstdint>

#include "ckernel.h"
#include "counters.h"
#include "llk_defs.h"
#include "llk_memory_checks.h"
#include "params.h"
#include "perf.h"
#include "profiler.h"
#include "quasar_test_common.h"
#include "sfpu_stub.h"

constexpr std::uint32_t TILES_PER_SEQ = TOPK_XL_K == 2048 ? 2 : 1;

constexpr bool INDEX_OP_ROW_MAJOR  = TOPK_XL_INDEX_OP == 0;
constexpr bool INDEX_OP_SEPARATE   = TOPK_XL_INDEX_OP == 1;
constexpr bool INDEX_OP_REMOVE_MSB = TOPK_XL_INDEX_OP == 2;

constexpr bool SORT_MODE_DISPATCH   = TOPK_XL_SORT_MODE == 0;
constexpr bool SORT_MODE_GENERIC    = TOPK_XL_SORT_MODE == 1;
constexpr bool SORT_MODE_EARLY_EXIT = TOPK_XL_SORT_MODE == 2;
constexpr bool SORT_MODE_COLUMNS    = TOPK_XL_SORT_MODE == 3;

constexpr bool CHUNK_BASE_STATIC       = TOPK_XL_CHUNK_BASE_MODE == 0;
constexpr bool CHUNK_BASE_UPPER_STATIC = TOPK_XL_CHUNK_BASE_MODE == 1;

#ifdef TOPK_XL_MOVE_SEGMENT
constexpr bool MOVE_SEGMENT = true;
#else
constexpr bool MOVE_SEGMENT = false;
#endif

// The stimulus arrives sorted in sort-position order, so no local sort runs (and none consumes a SrcB valid).
#ifdef TOPK_XL_PRESORTED
constexpr bool PRESORTED = true;
#else
constexpr bool PRESORTED = false;
#endif

constexpr bool COLUMNS      = SORT_MODE_COLUMNS;
constexpr bool FUSED_E2E    = !COLUMNS && TOPK_XL_FUSED_E2E;
constexpr bool FUSED_REDUCE = !COLUMNS && !FUSED_E2E && TOPK_XL_FUSED_REDUCE;
constexpr bool CLASSIC      = !COLUMNS && !FUSED_E2E && !FUSED_REDUCE && INDEX_OP_ROW_MAJOR;
constexpr bool TERMINAL     = !COLUMNS && !FUSED_E2E && !FUSED_REDUCE && !INDEX_OP_ROW_MAJOR;

// A fused segment holds at most 32 chunks: the stamp's chunk-id field is 5 bits.
constexpr std::uint32_t SEGMENT_CHUNKS = 32;
constexpr std::uint32_t NUM_SEGMENTS   = FUSED_E2E ? (TOPK_XL_NUM_CHUNKS + SEGMENT_CHUNKS - 1) / SEGMENT_CHUNKS : 1;

static_assert(!COLUMNS || (TOPK_XL_K == 1024 && TOPK_XL_NUM_CHUNKS >= 2), "the column body is a K = 1024 multi-chunk flow");
static_assert(!SORT_MODE_EARLY_EXIT || (TERMINAL && TOPK_XL_K >= 1024), "the early-exit sort is a single-chunk K >= 1024 flow");
static_assert(!TERMINAL || TOPK_XL_NUM_CHUNKS == 1, "the terminal index ops are single-chunk");
static_assert(!MOVE_SEGMENT || (TERMINAL && INDEX_OP_SEPARATE && TOPK_XL_K == 2048), "the segment move is a K = 2048 Separate flow");
static_assert(!PRESORTED || SORT_MODE_DISPATCH, "a presorted stimulus replaces the dispatch sort only");

constexpr std::uint32_t LOCAL_SORT_SRCB_VALIDS = PRESORTED ? 0 : 1;

// Fused merges read the second run one sequence further on; unfused ones past the value and index regions.
constexpr std::uint32_t FUSED_SLOT1   = TILES_PER_SEQ;
constexpr std::uint32_t UNFUSED_SLOT1 = 2 * TILES_PER_SEQ;

constexpr std::uint32_t segment_base(const std::uint32_t segment)
{
    return segment == 0 ? 0 : UNFUSED_SLOT1;
}

constexpr std::uint32_t segment_first_chunk(const std::uint32_t segment)
{
    return segment * SEGMENT_CHUNKS;
}

constexpr std::uint32_t segment_last_chunk(const std::uint32_t segment)
{
    return (segment + 1 == NUM_SEGMENTS) ? TOPK_XL_NUM_CHUNKS - 1 : segment_first_chunk(segment) + SEGMENT_CHUNKS - 1;
}

constexpr std::uint32_t PACK_BASE            = MOVE_SEGMENT ? 4 : 0;
constexpr std::uint32_t OUTPUT_TILES_PER_ROW = ((COLUMNS || (TERMINAL && INDEX_OP_REMOVE_MSB)) ? 1 : 2) * TILES_PER_SEQ;

// Dummy SrcB valids the math thread consumes for chunk `chunk`: one per local sort (not the early-exit one) and one
// per rebuild (not the column rebuild). The row epilogue's rebuilds are counted on the last chunk.
constexpr std::uint32_t chunk_srcb_valids(const std::uint32_t chunk)
{
    if constexpr (COLUMNS)
    {
        return 0;
    }
    else if constexpr (FUSED_E2E)
    {
        const std::uint32_t segment = chunk / SEGMENT_CHUNKS;
        const bool merges           = chunk != segment_first_chunk(segment);
        const bool segment_merge    = segment > 0 && chunk == segment_last_chunk(segment);
        return LOCAL_SORT_SRCB_VALIDS + (merges ? 1 : 0) + (segment_merge ? 1 : 0);
    }
    else if constexpr (FUSED_REDUCE)
    {
        return LOCAL_SORT_SRCB_VALIDS + (chunk > 0 ? 1 : 0);
    }
    else if constexpr (CLASSIC)
    {
        return LOCAL_SORT_SRCB_VALIDS + ((chunk > 0 || TOPK_XL_NUM_CHUNKS == 1) ? 1 : 0);
    }
    else
    {
        return SORT_MODE_EARLY_EXIT ? 0 : LOCAL_SORT_SRCB_VALIDS;
    }
}

#ifdef LLK_TRISC_UNPACK

#include "ckernel_buf_desc.h"
#include "llk_math_common.h"
#include "llk_unpack_common.h"
#include "llk_unpack_unary_operand.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_A = params.buffer_A;
#endif
    {
        START_PERF_MEASURE("INIT")

        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_A[0]), formats.unpack_A_src);
        constexpr std::uint8_t bfd_unpack = ckernel::trisc::BFD_ID_UNP0;
        // The 32-bit Dest A2D datacopy is an ELWADD, so SrcA and SrcB are configured and made valid together.
        _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(
            static_cast<DataFormat>(formats.unpack_A_dst), static_cast<DataFormat>(formats.unpack_A_dst));
        _llk_unpack_unary_operand_init_<p_unpacr::UNP_A, false /*transpose*/, is_fp32_dest_acc_en>(bfd_unpack, ckernel::DEFAULT_TENSOR_SHAPE, 1 /*num_tiles*/);
        // Unpack is never a Dest dvalid client here: the FPU hands Dest to pack (see the math thread).
        set_up_zero_dest_dvalid_handshake_for_unpack();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        // PACK_ISOLATE packs whatever Dest already holds, so unpack stays out of it.
        if constexpr (PERF_RUN_TYPE != PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t row = 0; row < TOPK_XL_NUM_ROWS; ++row)
                {
                    for (std::uint32_t chunk = 0; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
                    {
                        if constexpr (PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
                        {
                            // Stand-in for the real copy: the A2D datacopy is an ELWADD, and the unary unpack MOP
                            // sets SrcB dvalid through nop_insn_for_unused_unpacker_engine, so math consumes one
                            // SrcA and one SrcB per tile. Post those without the L1 reads.
                            _perf_unpack_loop_set_valid<true /*set_a*/, true /*set_b*/>(TILES_PER_SEQ);
                        }
                        else
                        {
                            for (std::uint32_t t = 0; t < TILES_PER_SEQ; ++t)
                            {
                                _llk_unpack_unary_operand_<p_unpacr::UNP_A>(
                                    (row * TOPK_XL_NUM_CHUNKS + chunk) * TILES_PER_SEQ + t, ckernel::DEFAULT_TENSOR_SHAPE);
                            }
                        }
                        // Dummy SrcB valids the SFPU phases consume: no L1 traffic, so they are the same in every run type.
                        for (std::uint32_t v = 0; v < chunk_srcb_valids(chunk); ++v)
                        {
                            _llk_unpack_set_srcB_dummy_valid_();
                        }
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_UNPACK

#ifdef LLK_TRISC_MATH

#include "cfg_defines.h"
#include "cmath_common.h"
#include "llk_math_common.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_math_eltwise_unary_sfpu.h"
#include "params.h"

// The LLK wrappers read the compute kernel's DST_SYNC_MODE / DST_ACCUM_MODE.
constexpr ckernel::DstSync DST_SYNC_MODE = dest_sync;
constexpr bool DST_ACCUM_MODE            = is_fp32_dest_acc_en;

#include "llk_sfpu/llk_math_eltwise_unary_sfpu_topk_xl.h"

using namespace ckernel;

constexpr std::uint32_t K = TOPK_XL_K;

constexpr std::uint32_t CHUNK_BASE_HI16 = (TOPK_XL_CHUNK_BASE >> 16) & 0xFFFF;
constexpr std::uint32_t CHUNK_BASE_LO16 = TOPK_XL_CHUNK_BASE & 0xFFFF;

DataFormat math_format = DataFormat::Float16_b;

// The datacopy MOP, ADDR_MOD_0/1 and tile-shape GPR are untouched by the topk_xl phases (they use ADDR_MOD_6/7 and
// the replay buffer), so the datacopy is initialised once per kernel.
inline void copy_init()
{
    _llk_math_eltwise_unary_datacopy_init_<DataCopyType::A2D, is_fp32_dest_acc_en>(ckernel::DEFAULT_TENSOR_SHAPE /*32x32*/);
}

// The topk_xl init programs the MOV-ops ALU format for its face transposes, so each copy restores the default format.
inline void copy_chunk(const std::uint32_t slot)
{
    _configure_alu_cfg_<AluCfgType::DEFAULT, is_fp32_dest_acc_en>(math_format, math_format);
    for (std::uint32_t t = 0; t < TILES_PER_SEQ; ++t)
    {
        _llk_math_eltwise_unary_datacopy_(slot + t);
    }
}

inline void stamp(const std::uint32_t slot)
{
    llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_init();
    llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices<K, TOPK_XL_CORE_ID, TOPK_XL_LSB_ROW_MAJOR>(slot);
}

template <std::uint32_t KK = K>
inline void local_sort(const std::uint32_t slot, const bool ascending)
{
    if constexpr (PRESORTED)
    {
        return;
    }
    llk_math_eltwise_unary_sfpu_topk_xl_init<KK, true /*fused*/>();
    if constexpr (SORT_MODE_EARLY_EXIT || SORT_MODE_COLUMNS)
    {
        llk_math_eltwise_unary_sfpu_topk_xl_local_sort_generic<KK, true /*early_exit_K64*/>(slot, ascending);
    }
    else if constexpr (SORT_MODE_GENERIC)
    {
        llk_math_eltwise_unary_sfpu_topk_xl_local_sort_generic<KK, false /*early_exit_K64*/>(slot, ascending);
    }
    else
    {
        llk_math_eltwise_unary_sfpu_topk_xl_local_sort<KK>(slot, ascending);
    }
}

template <bool FUSED>
inline void merge_stage_init()
{
    if constexpr (TOPK_XL_REINIT_AFTER_COPY)
    {
        if constexpr (FUSED)
        {
            llk_math_eltwise_unary_sfpu_topk_xl_reinit_mop_after_copy<FUSED, K>();
        }
        else
        {
            llk_math_eltwise_unary_sfpu_topk_xl_reinit_unfused_rebuild_after_copy();
        }
    }
    else
    {
        llk_math_eltwise_unary_sfpu_topk_xl_init<K, FUSED>();
    }
}

template <bool FUSED>
inline void merge_and_rebuild(const std::uint32_t base, const bool ascending)
{
    merge_stage_init<FUSED>();
    llk_math_eltwise_unary_sfpu_topk_xl_merge<K, FUSED>(base);
    llk_math_eltwise_unary_sfpu_topk_xl_rebuild<K, FUSED>(base, ascending);
}

inline void chunk_base_init()
{
    if constexpr (CHUNK_BASE_STATIC)
    {
        llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init_static<CHUNK_BASE_HI16, CHUNK_BASE_LO16>();
    }
    else if constexpr (CHUNK_BASE_UPPER_STATIC)
    {
        llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init_upper<CHUNK_BASE_HI16>(CHUNK_BASE_LO16);
    }
    else
    {
        llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_init(TOPK_XL_CHUNK_BASE);
    }
}

template <std::uint32_t KK>
inline void columns_row()
{
    // Descending columns merge with ascending ones, so every merged column is bitonic.
    copy_chunk(0 /*slot*/);
    stamp(0 /*slot*/);
    local_sort<KK>(0 /*slot*/, false /*ascending*/);
    for (std::uint32_t chunk = 1; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
    {
        copy_chunk(FUSED_SLOT1);
        stamp(FUSED_SLOT1);
        local_sort<KK>(FUSED_SLOT1, true /*ascending*/);
        llk_math_eltwise_unary_sfpu_topk_xl_merge<K, true /*fused*/>(0 /*dst_index*/);
        llk_math_eltwise_unary_sfpu_topk_xl_rebuild_columns<KK>(0 /*dst_index*/, TOPK_XL_ASCENDING && chunk + 1 == TOPK_XL_NUM_CHUNKS);
    }
}

template <std::uint32_t KK>
inline void fused_e2e_row()
{
    for (std::uint32_t segment = 0; segment < NUM_SEGMENTS; ++segment)
    {
        const std::uint32_t base  = segment_base(segment);
        const std::uint32_t first = segment_first_chunk(segment);
        const std::uint32_t last  = segment_last_chunk(segment);
        // The final run ends in TOPK_XL_ASCENDING; a later segment ends ascending to feed the unfused merge.
        const bool last_ascending = segment > 0 ? true : (NUM_SEGMENTS == 1 && TOPK_XL_ASCENDING);

        for (std::uint32_t chunk = first; chunk <= last; ++chunk)
        {
            const bool lone                            = first == last;
            const std::uint32_t slot                   = chunk == first ? base : base + FUSED_SLOT1;
            [[maybe_unused]] const bool sort_ascending = chunk == first ? (lone && segment > 0) : true;
            copy_chunk(slot);
            llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_init();
            llk_math_eltwise_unary_sfpu_topk_xl_add_lsb_indices_rt<K>(slot, chunk % SEGMENT_CHUNKS);
            // Match TTNN's reduce_segmented_row: full fused init only on the row's first chunk, and
            // reinit_fused_after_stamp for every subsequent chunk including segments entered after an unfused merge.
            if (segment == 0 && chunk == first)
            {
                llk_math_eltwise_unary_sfpu_topk_xl_init<K, true /*fused*/>();
            }
            else
            {
                llk_math_eltwise_unary_sfpu_topk_large_indices_reinit_fused_after_stamp<K>();
            }
            if constexpr (!PRESORTED)
            {
                llk_math_eltwise_unary_sfpu_topk_xl_local_sort<K>(slot, sort_ascending);
            }
            if (chunk != first)
            {
                llk_math_eltwise_unary_sfpu_topk_xl_merge<K, true /*fused*/>(base);
                llk_math_eltwise_unary_sfpu_topk_xl_rebuild<K, true /*fused*/>(base, last_ascending && chunk == last);
            }
        }

        llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global_init();
        const std::uint32_t seg_base = TOPK_XL_SEG_BASE + segment * SEGMENT_CHUNKS * K;
        if (seg_base != 0)
        {
            llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global_base<K>(base, seg_base);
        }
        else
        {
            llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_global<K>(base);
        }

        if (segment > 0)
        {
            merge_and_rebuild<false /*FUSED*/>(0 /*base*/, TOPK_XL_ASCENDING && segment + 1 == NUM_SEGMENTS);
        }
    }
}

template <std::uint32_t KK>
inline void fused_reduce_row()
{
    copy_chunk(0 /*slot*/);
    stamp(0 /*slot*/);
    local_sort<KK>(0 /*slot*/, false /*ascending*/);
    for (std::uint32_t chunk = 1; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
    {
        copy_chunk(FUSED_SLOT1);
        stamp(FUSED_SLOT1);
        local_sort<KK>(FUSED_SLOT1, true /*ascending*/);
        merge_and_rebuild<true /*FUSED*/>(0 /*base*/, TOPK_XL_ASCENDING && chunk + 1 == TOPK_XL_NUM_CHUNKS);
    }
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_init(TOPK_XL_GROUP_SHIFT);
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices<K, TOPK_XL_GROUP_ID>(0 /*dst_index*/);
}

template <std::uint32_t KK>
inline void classic_chunk(const std::uint32_t slot, const bool ascending)
{
    copy_chunk(slot);
    stamp(slot);
    local_sort<KK>(slot, ascending);
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_reinit();
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major<K>(slot);
    llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_row_major_advance_chunk_base<K>();
}

template <std::uint32_t KK>
inline void classic_row()
{
    chunk_base_init();
    classic_chunk<KK>(0 /*slot*/, false /*ascending*/);
    for (std::uint32_t chunk = 1; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
    {
        classic_chunk<KK>(UNFUSED_SLOT1, true /*ascending*/);
        merge_and_rebuild<false /*FUSED*/>(0 /*base*/, TOPK_XL_ASCENDING && chunk + 1 == TOPK_XL_NUM_CHUNKS);
    }
    if constexpr (TOPK_XL_NUM_CHUNKS == 1)
    {
        llk_math_eltwise_unary_sfpu_topk_xl_init<K, false /*fused*/>();
        llk_math_eltwise_unary_sfpu_topk_xl_rebuild<K, false /*fused*/>(0 /*dst_index*/, TOPK_XL_ASCENDING);
    }
    llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices_init();
    llk_math_eltwise_unary_sfpu_topk_large_indices_mark_neginf_indices<K>(0 /*dst_index*/);
}

template <std::uint32_t KK>
inline void terminal_row()
{
    copy_chunk(0 /*slot*/);
    stamp(0 /*slot*/);
    local_sort<KK>(0 /*slot*/, TOPK_XL_ASCENDING);
    if constexpr (MOVE_SEGMENT)
    {
        llk_math_eltwise_unary_sfpu_topk_large_indices_move_segment_result<KK>(0 /*dst_index*/);
    }
    if constexpr (INDEX_OP_SEPARATE)
    {
        llk_math_eltwise_unary_sfpu_topk_xl_separate_indices_init(TOPK_XL_GROUP_SHIFT);
        llk_math_eltwise_unary_sfpu_topk_xl_separate_indices<K, TOPK_XL_GROUP_ID>(PACK_BASE);
    }
    else
    {
        llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values_init();
        llk_math_eltwise_unary_sfpu_topk_xl_remove_msb_values<K>(0 /*dst_index*/);
    }
}

// A template, so the flows this variant does not select are never instantiated.
template <std::uint32_t KK>
inline void run_row()
{
    if constexpr (COLUMNS)
    {
        columns_row<KK>();
    }
    else if constexpr (FUSED_E2E)
    {
        fused_e2e_row<KK>();
    }
    else if constexpr (FUSED_REDUCE)
    {
        fused_reduce_row<KK>();
    }
    else if constexpr (CLASSIC)
    {
        classic_row<KK>();
    }
    else
    {
        terminal_row<KK>();
    }
}

void run_kernel(RUNTIME_PARAMETERS params)
{
#if defined(RUNTIME_FORMATS) && !defined(SPEED_OF_LIGHT)
    const FormatConfig& formats = params.formats;
#endif
    {
        START_PERF_MEASURE("INIT")

        math_format = static_cast<DataFormat>(formats.math);
        _llk_math_srcAB_hw_configure_<is_fp32_dest_acc_en>(math_format, math_format);
        _llk_math_eltwise_sfpu_init_();

        // The SFPU phases interleave with the datacopies and face transposes of one Dest section, so only the FPU is a
        // dvalid client; the SFPU orders behind the FPU through the SFPU start stall.
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::FPU>();
        }
        else
        {
            // No pack to hand Dest to: run the FPU without its half of the chain.
            set_up_zero_dest_dvalid_handshake_for_math();
        }
        set_up_zero_dest_dvalid_handshake_for_sfpu();
        copy_init();
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::MATH_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t row = 0; row < TOPK_XL_NUM_ROWS; ++row)
                {
                    run_row<K>();

                    wait_sfpu_idle();
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        // Hand Dest to pack.
                        _llk_math_set_dvalid_<p_cleardvalid::FPU, dest_sync>();
                    }
                }
            }
            // Let every queue drain before this thread returns, so TILE_LOOP spans the real work.
            wait_sfpu_idle();
            wait_fpu_idle();
            wait_mop_idle();
        }
        else if constexpr (PERF_RUN_TYPE == PerfRunType::UNPACK_ISOLATE)
        {
            // Stand-in for the real copy: consume exactly what the unpack thread posts per chunk.
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t row = 0; row < TOPK_XL_NUM_ROWS; ++row)
                {
                    for (std::uint32_t chunk = 0; chunk < TOPK_XL_NUM_CHUNKS; ++chunk)
                    {
                        _perf_math_loop_clear_valid<true /*clear_a*/, true /*clear_b*/>(TILES_PER_SEQ);
                        _perf_math_loop_clear_valid<false /*clear_a*/, true /*clear_b*/>(chunk_srcb_valids(chunk));
                    }
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_MATH

#ifdef LLK_TRISC_PACK

#include "cfg_defines.h"
#include "ckernel_buf_desc.h"
#include "llk_pack.h"
#include "llk_pack_common.h"
#include "params.h"

void run_kernel(RUNTIME_PARAMETERS params)
{
#ifndef SPEED_OF_LIGHT
    const Operand& buffer_Res = params.buffer_Res;
#endif
    {
        START_PERF_MEASURE("INIT")

        // Fused keys, values and indices leave Dest as raw 32-bit words: the packer moves Int32 unconverted.
        ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_PACK0>(
            ckernel::DEFAULT_TENSOR_SHAPE, L1_ADDRESS(buffer_Res[0]), static_cast<std::uint32_t>(DataFormat::Int32));
        constexpr std::uint8_t bfd_pack = ckernel::trisc::BFD_ID_PACK0;
        _llk_pack_hw_configure_<p_pacr::PACK0, is_fp32_dest_acc_en>(DataFormat::Int32, ckernel::ReluConfig::none());
        _llk_pack_init_(bfd_pack, ckernel::DEFAULT_TENSOR_SHAPE, OUTPUT_TILES_PER_ROW);
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
        {
            set_up_fpu_to_pack_dest_dvalid_chain<dest_dvalid_client::PACK>();
        }
        else
        {
            // No math to wait for: pack whatever Dest holds.
            set_up_zero_dest_dvalid_handshake_for_pack();
        }
        PROFILER_SYNC();
    }
    {
        START_PERF_MEASURE("TILE_LOOP")
        if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1 || PERF_RUN_TYPE == PerfRunType::PACK_ISOLATE)
        {
            for (std::uint32_t loop = 0; loop < LOOP_FACTOR; ++loop)
            {
                for (std::uint32_t row = 0; row < TOPK_XL_NUM_ROWS; ++row)
                {
                    _llk_pack_(PACK_BASE, row * OUTPUT_TILES_PER_ROW /*tile index*/, ckernel::DEFAULT_TENSOR_SHAPE);
                    if constexpr (PERF_RUN_TYPE == PerfRunType::L1_TO_L1)
                    {
                        _llk_pack_dest_dvalid_section_done_<dest_sync, is_fp32_dest_acc_en>();
                    }
                    // Per-row wait_pack_idle is the functional program's own serialization, not perf scaffolding.
                    ckernel::wait_pack_idle();
                }
            }
        }
        PROFILER_SYNC();
    }
}

#endif // LLK_TRISC_PACK
