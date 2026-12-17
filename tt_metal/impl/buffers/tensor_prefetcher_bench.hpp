// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Benchmarking only, shared by the host and the dispatch-engine Tensor prefetcher kernels. With
// TT_METAL_TENSOR_PREFETCHER_BENCH set, fast dispatch reserves a bench area right after the Tensor prefetcher region
// and the kernels report into it (kernels/tensor_prefetcher_bench.h): microbenchmarks of the data-movement core's
// caches and NoC ops, run once at kernel start, and counters of where the reader's and the pusher's cycles go. Offsets
// below are from the area's base. Production builds never set the variable, and then none of this is compiled in.

#include <stdint.h>

namespace tt::tt_metal::tensor_prefetcher_bench {

inline constexpr uint32_t kAreaBytes = 8192;

// Each kernel's microbenchmark results, kMicroWords words, written once at start.
inline constexpr uint32_t kReaderMicroOffset = 0;
inline constexpr uint32_t kPusherMicroOffset = 256;
inline constexpr uint32_t kMicroWords = 64;
// Each kernel's profile counters, kProfileWords words, cumulative over the kernel's life and published as each tensor
// finishes.
inline constexpr uint32_t kReaderProfileOffset = 512;
inline constexpr uint32_t kPusherProfileOffset = 768;
inline constexpr uint32_t kProfileWords = 64;
// Hand-shake flags between the two kernels' microbenchmarks, a line each.
inline constexpr uint32_t kFlagsOffset = 1024;
// The mode word, which the host writes while the kernels are idle and they read as each tensor starts: kModeNoProfile
// stops a PROFILE build counting (so one build measures with and without the counters' cost), and kModeRealSource
// has a FAKE_DRAM build read DRAM after all. 0, the area's initial value, keeps what the build was compiled for.
inline constexpr uint32_t kModeOffset = kFlagsOffset + 7 * 64;
inline constexpr uint32_t kModeNoProfile = 1u << 0;
inline constexpr uint32_t kModeRealSource = 1u << 1;
// The data-movement core's hardware event counters 3-6: the host writes one mhpmevent selector a word ((event mask <<
// 8) | event set), and a PROFILE build programs them as each tensor starts and counts each over push_tensor and
// stage_tensor. All four 0 leaves the counters alone.
inline constexpr uint32_t kPmcOffset = kModeOffset + 4;
inline constexpr uint32_t kNumPmc = 4;
// Lines the microbenchmarks load, store and write over the NoC.
inline constexpr uint32_t kScratchOffset = 2048;

inline constexpr uint32_t kMicroMagic = 0x7B0E5C1D;
// Iterations each timed microbenchmark runs; a result is the total over all of them.
inline constexpr uint32_t kMicroIters = 32;

// The pusher's microbenchmarks: cycles for kMicroIters of each op on its own, unless marked otherwise. "Chain" loads
// each depend on the last, so they time the load-to-use latency; the rest time issue.
enum PusherMicro : uint32_t {
    kPusherMagic = 0,
    kPusherIters,
    kEmptyLoop,             // the timing loop alone
    kCachedLoadChain,       // cached load that hits the L1 D$
    kCachedStore,           // cached store that hits the L1 D$
    kUncachedLoadChain,     // load through MEM_L1_UNCACHED_BASE
    kUncachedStore,         // store through MEM_L1_UNCACHED_BASE
    kUncachedStoreLoad,     // uncached store, then an uncached load of the same word
    kFence,                 // fence alone
    kL1FlushDirty,          // cached store, then flush_l1_dcache(line)
    kL1FlushClean,          // flush_l1_dcache(line) of a clean line
    kL1Invalidate,          // invalidate_l1_dcache(line)
    kL2FlushDirty,          // cached store, then flush_l2_cache_line(line)
    kL2FlushClean,          // flush_l2_cache_line(line) of a clean line
    kL2Invalidate,          // invalidate_l2_cache_line(line), fenced
    kL2InvalidateAsync,     // invalidate_l2_cache_line_async(line), no fences
    kL2HitLoad,             // invalidate_l1_dcache(line), then a cached load: refill from L2 (includes the invalidate)
    kTl1Load,               // invalidate L2 and L1 D$ lines, then a cached load: refill from TL1 (includes both)
    kWriteTridSentQuery,    // ncrisc_noc_nonposted_write_with_transaction_id_sent, nothing in flight
    kReadTridFlushedQuery,  // ncrisc_noc_read_with_transaction_id_flushed, nothing in flight
    kAtomicIssue,           // posted noc_fast_atomic_increment to this core's L1 (as a pipe credit is)
    kWrite64Issue,          // 64 B noc_async_write to this core's L1, issue only
    kWrite16KIssue,         // 16 KiB noc_async_write to this core's L1, issue only (kMicroIters / 4 of them)
    kWrite64SentLatency,    // 64 B write, issue until the transaction id's writes have left L1
    kWrite64AckLatency,     // 64 B write, issue until acked (noc_async_write_barrier_with_trid)
    kRead64Latency,         // 64 B NoC read of this core's L1, issue until landed
    kPingPongCached,        // kMicroIters round trips with the reader through cached words on separate lines
    kPingPongCachedOk,      // 1 if every round trip completed, 0 if a poll timed out (no coherence)
    kPingPongUncached,      // the same through the uncached alias
    kPingPongUncachedOk,
    kRdcycle,             // two back-to-back rdcycles
    kWrite16KAckLatency,  // 16 KiB write, issue until acked
    // "Sampled" ops: each call timed alone between two clock reads, with the setup before it untimed; less
    // kEmptySample (the clock reads around nothing) per call.
    kEmptySample,             // sampled: nothing
    kUncachedLoadPair,        // two independent uncached loads, both used
    kRemuwChain,              // remuw by a divisor of 1 known only at run time (receiver % threads), dependent
    kDivuwChain,              // divuw by 8192 known only at run time, dependent
    kPacketTagsPair,          // noc_set_packet_tags to flush, then back
    kWrite8KIssueIdle,        // sampled: 8 KiB write issue, the command buffer idle
    kTaggedWrite8KIssueIdle,  // sampled: tags to flush, 8 KiB write issue, tags back (a run's tail), idle
    kWrite8KIssueAfter64K,    // sampled: 8 KiB write issue right after a 64 KiB write on the same command buffer
    kTaggedWrite8KAfter64K,   // sampled: the tail sequence right after a 64 KiB write on the same command buffer
    kAtomicIssueAfter64K,     // sampled: posted atomic issue right after a 64 KiB write
    kWrite64KSentLatency,     // 64 KiB write, issue until its transaction id has left L1 (kMicroIters / 4 of them)
    // The DE's other ways for its DMs to signal each other: a tile counter (a store adds to posted or acked; a load
    // returns occupancy or free space) through the RoCC instruction or its MMIO address, and a scratch register.
    kTcReadChain,       // RoCC read of a tile counter's occupancy, dependent
    kTcPost,            // RoCC posted increment
    kTcPostRead,        // RoCC posted increment, then a RoCC read of the occupancy
    kTcMmioReadChain,   // load of the occupancy through the MMIO address, dependent
    kTcMmioPost,        // posted increment through the MMIO address
    kScratchReadChain,  // load of a cluster_ctrl scratch register, dependent
    kScratchStore,      // store to a scratch register
    kPingPongTc,        // kMicroIters round trips with the reader: post one counter, wait on the other, ack it
    kPingPongTcOk,
    kPingPongScratch,  // the same through two scratch registers
    kPingPongScratchOk,
    kNumPusherMicro,
};

// The reader's microbenchmarks and the coherence checks it makes. A "stale" result counts loads that saw the old
// value out of kMicroIters (or is 1/0 for a one-off check); "new" is 1 if the new value was seen.
enum ReaderMicro : uint32_t {
    kReaderMagic = 0,
    kReaderIters,
    kCoherentLoad,             // cycles: cached load of a line the pusher just stored to through its cache
    kCoherentLoadStale,        // of those loads, how many saw the old value
    kUncachedLoadOfPeer,       // cycles: uncached load of a line the pusher just stored to through its cache
    kUncachedLoadOfPeerStale,  // of those, how many saw the old value (the pusher's line still dirty in cache)
    kCachedLoadAfterPeerUncachedStoreStale,  // reader caches a line, the pusher stores to it uncached: stale loads
    kNocWriteCachedStale,      // 1: a cached load after a NoC write to a line this core had cached saw the old value
    kNocWriteAfterL1InvNew,    // 1: after invalidate_l1_dcache only, the load saw the NoC-written value
    kNocWriteAfterL2InvNew,    // 1: after invalidate_l2_cache_line only
    kNocWriteAfterBothInvNew,  // 1: after invalidating the L2 line and then the L1 D$ line
    kNocReadOfDirtyNew,        // 1: a NoC read of a line dirty in this core's L1 D$ returned the cached store's value
    kNocReadAfterL1FlushNew,   // 1: ... after flush_l1_dcache only
    kNocReadAfterL2FlushNew,   // 1: ... after flush_l2_cache_line
    kSharedLineNocWordLost,    // 1: flushing a dirty line wrote the cached copy over a word the NoC had written to it
    kCachedPollSeesNocWrite,   // 1: polling a cached word saw a NoC write within kMicroIters * 1000 polls
    kNocWriteAfterFlushNew,    // 1: after flush_l1_dcache and flush_l2_cache_line (write back), the load saw it
    kNumReaderMicro,
};

// Profile counters. Cycles are the kernel's own rdcycle deltas.
enum PusherProfile : uint32_t {
    kPushTensorCycles = 0,    // inside push_tensor
    kPushLoops,               // passes of push_tensor's loop
    kPushIdleLoops,           // passes that neither credited nor wrote
    kPushRuns,                // runs written
    kPushBlocks,              // blocks written
    kPushCreditCycles,        // inside credit_sent
    kPushCredits,             // runs credited
    kPushIssueCycles,         // writing runs (head and tail)
    kPushStagedReloads,       // loads of a receiver's staged count from L1
    kPushSpaceCycles,         // asking the pipe for ring space
    kPushWaitReceiverLoops,   // idle passes with a staged block waiting for ring space
    kPushWaitReaderLoops,     // idle passes waiting for the reader to stage
    kPushWaitFlightLoops,     // idle passes with only runs in flight left
    kPushScanCycles,          // inside the scan for new runs, less issue and space
    kPushCreditAtomicCycles,  // of kPushCreditCycles, issuing the credit atomics
    kPushTailCycles,          // in issue_tail, wherever it is called (part of kPushIssueCycles inside the scan)
    kPushIdleCycles,          // in the branch of a pass that neither credited nor wrote
    kPushTensorInstret,       // instructions retired inside push_tensor (with kPushTensorCycles, its IPC)
    kPushRequestCycles,       // serving PREFETCH slots, from the slot's first tensor to its finish
    kPushBoundaryCycles,      // of those, between tensors: planning, waiting for the reader's plan, rebuilding pipes
    kPushPlanWaitCycles,      // of the boundaries, waiting for the reader to plan the tensor's blocks
    kPushPmc,                 // kNumPmc words: the hardware counters' counts inside push_tensor (kPmcOffset)
    kNumPusherProfile = kPushPmc + kNumPmc,
};
enum ReaderProfile : uint32_t {
    kStageTensorCycles = 0,  // inside stage_tensor
    kStageLoops,
    kStageIdleLoops,
    kStagePasses,           // passes issued
    kStageReads,            // reads issued (one per receiver per pass)
    kStageLandCycles,       // inside land_passes
    kStageWaitPusherLoops,  // idle passes with a share full
    kStageQueueFullLoops,   // idle passes with every id in flight
    kStagePushedReloads,    // loads of a receiver's pushed count from L1
    kStageReadIssueCycles,  // inside source.read
    kStageTensorInstret,    // instructions retired inside stage_tensor
    kStageRequestCycles,    // serving PREFETCH slots, through landing the last pass
    kStageBoundaryCycles,   // of those, between tensors: planning, laying the ring out, the group selector
    kStagePmc,              // kNumPmc words: the hardware counters' counts inside stage_tensor (kPmcOffset)
    kNumReaderProfile = kStagePmc + kNumPmc,
};
static_assert(kNumPusherMicro <= kMicroWords && kNumReaderMicro <= kMicroWords);
static_assert(kNumPusherProfile <= kProfileWords && kNumReaderProfile <= kProfileWords);

}  // namespace tt::tt_metal::tensor_prefetcher_bench
