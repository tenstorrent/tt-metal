// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>

// Constants and layouts shared by the host programs and the kernels of sparse_kv_dispatch and its plan:
//   sparse_push::plan_table   the plan table, built by the plan, read by the dispatch;
//   sparse_push               the compact-buffer layout both agree on;
//   sparse_push_plan          the plan program's own constants.

namespace sparse_push {

// ---------------------------------------------------------------------------------------------------------------------
// Plan table: one per chip, one slot per owner (sparse_kv_dispatch's inbox layout), in uint32 words:
//
//   words [0, 16)          header (kWord*)
//   words [96, 128)        the summary: bit u set when the slot's bitmap word u is nonzero (kWordHasSummary)
//   words [128, ...)       the owner's blocks' bitmap: one bit per cache row, kRowsPerWord rows per word, block by
//   block
// ---------------------------------------------------------------------------------------------------------------------
namespace plan_table {
constexpr uint32_t kMaxDevices = 32;   // owners per table
constexpr uint32_t kRowsPerWord = 32;  // bitmap rows per word (bits in a uint32)

// Header words.
constexpr uint32_t kWordActiveBlocks = 3;  // blocks the plan wrote; later bitmap words are stale
constexpr uint32_t kWordSplitBlock = 4;    // the block holding the chunk start; the prefix is the blocks before it
constexpr uint32_t kWordHasSplit = 7;      // built with a chunk start; without one, every row is in the prefix
constexpr uint32_t kWordHasSummary = 10;   // kSummaryMagic when words kSummaryOff.. hold the slot's summary
constexpr uint32_t kSummaryMagic = 0x53554D31u;  // "SUM1": not a stray value from an older table

// Word offsets of the sections. The summary covers slots of at most kSummaryWords * 32 words (else kWordHasSummary
// is 0).
constexpr uint32_t kSummaryOff = 96;
constexpr uint32_t kSummaryWords = 32;
constexpr uint32_t kBitmapOff = 128;
static_assert(kSummaryOff + kSummaryWords <= kBitmapOff);
}  // namespace plan_table

// ---------------------------------------------------------------------------------------------------------------------
// Compact buffer: a requester's buffer of dispatched rows, one run per owner in owner order, back to back, rank r of
// owner o at page run_base[o] + r. The plan rewrites the top-k indices to those pages and the dispatch lands rows
// there.
// ---------------------------------------------------------------------------------------------------------------------

// stripe_chunk at most 512 rows: a block's bitmap words fit one 64 B DRAM read.
constexpr uint32_t kMaxStripeChunk = 512;

}  // namespace sparse_push

// ---------------------------------------------------------------------------------------------------------------------
// Plan: the sparse_push_plan program (overview in kernels/sparse_push_plan.cpp).
// ---------------------------------------------------------------------------------------------------------------------
namespace sparse_push_plan {

// The plan's workers on a core: BRISC and NCRISC, plus the three TRISCs (they share the L1 loops; NoC work stays on
// BRISC and NCRISC).
constexpr uint32_t kWorkers = 5;

// Where the plan gets the chunk start (the prefix ends at the block holding it) from.
enum SplitSource : uint32_t {
    kNoSplit = 0,      // none: every row is in the prefix
    kSplitTensor = 1,  // a 1-element DRAM tensor, read on device (trace-safe)
    kSplitValue = 2,   // a runtime arg, patched per dispatch
};
constexpr uint32_t kChunkWords = 16;  // bitmap words per dirty chunk, the unit of the reduce step
constexpr uint32_t kChunkRows = kChunkWords * sparse_push::plan_table::kRowsPerWord;
constexpr uint32_t kMaxChunksPerCore = 32;  // a core's reduce chunks are the bits of one map word
// Words between a rank range's per-owner counts: num_devices, padded so each range is whole 16 B L1 transfers.
constexpr uint32_t owner_stride(uint32_t num_devices) { return (num_devices + 3) / 4 * 4; }

// Scratch arrays are padded to whole kArrayPadWords (64 B), so each starts 64 B aligned.
constexpr uint32_t kArrayPadWords = 16;
constexpr uint32_t pad_words(uint32_t words) { return (words + kArrayPadWords - 1) / kArrayPadWords * kArrayPadWords; }

// Circular buffers (L1 buffers of every plan core).
enum Cb : uint32_t {
    kTableImage = 0,   // this core's copy of the whole plan table
    kIdx = 1,          // this core's indices, rewritten in place
    kDirtyChunks = 2,  // one flag byte per chunk this core touched
    kDirtyMaps = 3,    // the DirtyMap arrays below
    kScratch = 4,      // as a reducer: the chunk copies the other cores pushed
    kPartials = 5,     // [range][owner]: the owner's needed rows in the range
    kMisc = 6,         // single words shared by the workers (kMisc* below)
    kBuckets = 7,      // step 1's buckets, then step 2's copy lists
    kWordRanks = 8,    // [word]: the owner's needed rows before the word, within its range
};

// kDirtyMaps: three arrays of dirty_array_words(cores) words.
enum DirtyMap : uint32_t {
    kMyDirtyMap = 0,  // [reducer]: bit k set if this core dirtied the reducer's k-th chunk
    kColumn = 1,      // [core]: that core's map word for this core, added in by the core
    kRowEnds = 2,     // [core]: the core's largest needed row + 1, gathered on core 0
    kNumDirtyMaps = 3,
};
constexpr uint32_t dirty_array_words(uint32_t cores) { return pad_words(cores); }

// Words of kMisc. Each group starts on a 16-word (64 B) boundary, so it can be a NoC transfer source or target.
constexpr uint32_t kMiscActiveBlocks = 0;  // BRISC -> workers: blocks with any needed row
constexpr uint32_t kMiscChunks = 1;        // BRISC -> workers: how many reduce chunks this core owns
constexpr uint32_t kMiscRanges = 2;        // BRISC -> workers: rank ranges over the active blocks
constexpr uint32_t kMiscSplit = 16;        // the chunk start row, read from DRAM
constexpr uint32_t kMiscRowEnd = 32;       // [worker]: the largest row it scattered + 1
constexpr uint32_t kMiscGo = 48;           // core 0: the exchange's go value, multicast to every core
constexpr uint32_t kMiscTotals = 64;       // [owner]: rows this chip needs from the owner
constexpr uint32_t kMiscBase = 96;         // [owner]: the owner's compact-buffer run base
constexpr uint32_t kMiscBucketed = 128;    // [from * kWorkers + to]: rows worker `from` handed to worker `to`
constexpr uint32_t kMiscCopies = 160;      // [my_chunk]: how many cores pushed a copy of this core's chunk
static_assert(kMiscBase - kMiscTotals >= sparse_push::plan_table::kMaxDevices);
static_assert(kMiscBucketed - kMiscBase >= sparse_push::plan_table::kMaxDevices);
static_assert(kMiscCopies - kMiscBucketed >= kWorkers * kWorkers);
// The workers sync through these words (the TRISCs have no semaphore API): [0] the step BRISC started, [1] the bitmap
// is zero, [2 + worker] the worker's progress.
constexpr uint32_t kMiscSync = kMiscCopies + kMaxChunksPerCore;
constexpr uint32_t kMiscSyncWords = 2 + kWorkers;
constexpr uint32_t misc_words(uint32_t max_chunks) {
    return std::max(kMiscCopies + pad_words(max_chunks), kMiscSync + pad_words(kMiscSyncWords));
}

// Semaphores.
constexpr uint32_t kSemArrive = 0;  // core 0: arrivals at the cross-core exchange
constexpr uint32_t kSemGo = 1;      // every core: the exchange's go value from core 0
constexpr uint32_t kNumSems = 2;

}  // namespace sparse_push_plan
