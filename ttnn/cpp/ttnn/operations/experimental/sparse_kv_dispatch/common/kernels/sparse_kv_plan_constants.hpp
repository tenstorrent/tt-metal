// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

// ---------------------------------------------------------------------------------------------------------------------
// Plan table: one per chip, one slot per owner (sparse_kv_dispatch's inbox layout), in uint32 words:
//
//   words [0, 16)          header (kPlanTableWord*)
//   words [96, 128)        the summary: bit u set when the slot's bitmap word u is nonzero (kPlanTableWordHasSummary)
//   words [128, ...)       the owner's blocks' bitmap: one bit per cache row, kPlanTableRowsPerWord rows per word,
//   block by block
// ---------------------------------------------------------------------------------------------------------------------
constexpr uint32_t kPlanTableMaxDevices = 32;   // owners per table
constexpr uint32_t kPlanTableRowsPerWord = 32;  // bitmap rows per word (bits in a uint32)

// Header words.
constexpr uint32_t kPlanTableWordActiveBlocks = 3;  // blocks the plan wrote; later bitmap words are stale
constexpr uint32_t kPlanTableWordSplitBlock =
    4;                                          // the block holding the chunk start; the prefix is the blocks before it
constexpr uint32_t kPlanTableWordHasSplit = 7;  // built with a chunk start; without one, every row is in the prefix
constexpr uint32_t kPlanTableWordHasSummary =
    10;  // kPlanTableSummaryMagic when words kPlanTableSummaryOff.. hold the slot's summary
constexpr uint32_t kPlanTableSummaryMagic = 0x53554D31u;  // "SUM1": not a stray value from an older table

// Word offsets of the sections. The summary covers slots of at most kPlanTableSummaryWords * 32 words (else
// kPlanTableWordHasSummary is 0).
constexpr uint32_t kPlanTableSummaryOff = 96;
constexpr uint32_t kPlanTableSummaryWords = 32;
constexpr uint32_t kPlanTableBitmapOff = 128;
static_assert(kPlanTableSummaryOff + kPlanTableSummaryWords <= kPlanTableBitmapOff);

// ---------------------------------------------------------------------------------------------------------------------
// Compact buffer: a requester's buffer of dispatched rows, one run per owner in owner order, back to back, rank r of
// owner o at page run_base[o] + r. The plan rewrites the top-k indices to those pages and the dispatch lands rows
// there.
// ---------------------------------------------------------------------------------------------------------------------

// stripe_chunk at most 512 rows: a block's bitmap words fit one 64 B DRAM read.
constexpr uint32_t kMaxStripeChunk = 512;

// ---------------------------------------------------------------------------------------------------------------------
// Plan: the sparse_kv_plan program (overview in kernels/sparse_kv_plan.cpp).
// ---------------------------------------------------------------------------------------------------------------------

// The plan's workers on a core: BRISC and NCRISC, plus the three TRISCs (they share the L1 loops; NoC work stays on
// BRISC and NCRISC).
constexpr uint32_t kPlanWorkers = 5;

// All planner kernels receive the first two words. Only the data movement kernels need the rest.
struct PlanRuntimeArgs {
    enum : uint32_t { index_count, core_index, indices, table, compact, first_index, rank_table, chunk_start };
};

// Where the plan gets the chunk start (the prefix ends at the block holding it) from.
enum PlanSplitSource : uint32_t {
    kPlanNoSplit = 0,      // none: every row is in the prefix
    kPlanSplitTensor = 1,  // a 1-element DRAM tensor, read on device (trace-safe)
    kPlanSplitValue = 2,   // a runtime arg, patched per dispatch
};
constexpr uint32_t kPlanChunkWords = 16;  // bitmap words per dirty chunk, the unit of the reduce step
constexpr uint32_t kPlanChunkRows = kPlanChunkWords * kPlanTableRowsPerWord;
constexpr uint32_t kPlanMaxChunksPerCore = 32;  // a core's reduce chunks are the bits of one map word
// Words between a rank range's per-owner counts: num_devices, padded so each range is whole 16 B L1 transfers.
constexpr uint32_t plan_owner_stride(uint32_t num_devices) { return (num_devices + 3) / 4 * 4; }

// Scratch arrays are padded to whole kPlanArrayPadWords (64 B), so each starts 64 B aligned.
constexpr uint32_t kPlanArrayPadWords = 16;
constexpr uint32_t plan_pad_words(uint32_t words) {
    return (words + kPlanArrayPadWords - 1) / kPlanArrayPadWords * kPlanArrayPadWords;
}

// Circular buffers (L1 buffers of every plan core).
enum PlanCb : uint32_t {
    kPlanTableImage = 0,   // this core's bitmap image (a header's room, then the whole bitmap)
    kPlanIdx = 1,          // this core's indices, rewritten in place
    kPlanDirtyChunks = 2,  // one flag byte per chunk this core touched
    kPlanDirtyMaps = 3,    // the PlanDirtyMap arrays below
    kPlanScratch = 4,      // as a reducer: the chunk copies the other cores pushed
    kPlanPartials = 5,     // [range][owner]: the owner's needed rows in the range
    kPlanMisc = 6,         // single words shared by the workers (kPlanMisc* below)
    kPlanBuckets = 7,      // step 1's buckets, then step 2's copy lists
    kPlanWordRanks = 8,    // [word]: the owner's needed rows before the word, within its range
};

// kPlanDirtyMaps: three arrays of plan_dirty_array_words(cores) words.
enum PlanDirtyMap : uint32_t {
    kPlanMyDirtyMap = 0,  // [reducer]: bit k set if this core dirtied the reducer's k-th chunk
    kPlanColumn = 1,      // [core]: that core's map word for this core, added in by the core
    kPlanRowEnds = 2,     // [core]: the core's largest needed row + 1, gathered on core 0
    kPlanNumDirtyMaps = 3,
};
constexpr uint32_t plan_dirty_array_words(uint32_t cores) { return plan_pad_words(cores); }

// Words of kPlanMisc. Each group starts on a 16-word (64 B) boundary, so it can be a NoC transfer source or target.
constexpr uint32_t kPlanMiscActiveBlocks = 0;  // BRISC -> workers: blocks with any needed row
constexpr uint32_t kPlanMiscChunks = 1;        // BRISC -> workers: how many reduce chunks this core owns
constexpr uint32_t kPlanMiscRanges = 2;        // BRISC -> workers: rank ranges over the active blocks
constexpr uint32_t kPlanMiscSplit = 16;        // the chunk start row, read from DRAM
constexpr uint32_t kPlanMiscRowEnd = 32;       // [worker]: the largest row it scattered + 1
constexpr uint32_t kPlanMiscGo = 48;           // core 0: the exchange's go value, multicast to every core
constexpr uint32_t kPlanMiscTotals = 64;       // [owner]: rows this chip needs from the owner
constexpr uint32_t kPlanMiscBase = 96;         // [owner]: the owner's compact-buffer run base
constexpr uint32_t kPlanMiscBucketed = 128;    // [from * kPlanWorkers + to]: rows worker `from` handed to worker `to`
constexpr uint32_t kPlanMiscCopies = 160;      // [my_chunk]: how many cores pushed a copy of this core's chunk
static_assert(kPlanMiscBase - kPlanMiscTotals >= kPlanTableMaxDevices);
static_assert(kPlanMiscBucketed - kPlanMiscBase >= kPlanTableMaxDevices);
static_assert(kPlanMiscCopies - kPlanMiscBucketed >= kPlanWorkers * kPlanWorkers);
// The workers sync through these words (the TRISCs have no semaphore API): [0] the step BRISC started, [1] the bitmap
// is zero, [2 + worker] the worker's progress.
constexpr uint32_t kPlanMiscSync = kPlanMiscCopies + kPlanMaxChunksPerCore;
constexpr uint32_t kPlanMiscSyncWords = 2 + kPlanWorkers;
constexpr uint32_t plan_misc_words(uint32_t max_chunks) {
    return std::max(kPlanMiscCopies + plan_pad_words(max_chunks), kPlanMiscSync + plan_pad_words(kPlanMiscSyncWords));
}

// Semaphores.
constexpr uint32_t kPlanSemArrive = 0;  // core 0: arrivals at the cross-core exchange
constexpr uint32_t kPlanSemGo = 1;      // every core: the exchange's go value from core 0
constexpr uint32_t kPlanNumSems = 2;
