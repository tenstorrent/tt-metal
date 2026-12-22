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
// TRACE (not with MICRO, whose scratch lines these overlap): each kernel records its events, with the cycle each
// happened at, into its own cached lines of the area, and copies them out when a request finishes. The host arms a
// recording by changing the generation word; a kernel then skips the next kTraceSkipWord events it sees and records
// the kTraceEvents after them. An event is one word, trace_word(). Both kernels run on the dispatch engine's clock,
// and their cycle counters differ by a constant the events themselves bound: a count is never seen before it is
// published.
inline constexpr uint32_t kTraceEvents = 256;
inline constexpr uint32_t kPusherTraceStageOffset = 2048;
inline constexpr uint32_t kReaderTraceStageOffset = 3072;
inline constexpr uint32_t kPusherTraceOffset = 4096;
inline constexpr uint32_t kReaderTraceOffset = 5120;
// Host-written: the generation word, then the events to skip.
inline constexpr uint32_t kTraceControlOffset = 6144;
// Events each kernel has copied out, a line apart.
inline constexpr uint32_t kPusherTraceCountOffset = 6144 + 64;
inline constexpr uint32_t kReaderTraceCountOffset = 6144 + 128;
// TRACE_RING (with TRACE): each kernel keeps its newest kTraceEvents events instead, with nothing armed or skipped, and
// answers dump requests. When the host changes the request word, each kernel copies its events out, as at a request's
// end, and writes kDumpWords words at its dump offset: the request it answers (written last), where the kernel is
// (TraceWhere), its cycle count, then words of its own state. A kernel looks at the request word once every
// kDumpPollPeriod looks at the terminate word, so one that waits anywhere it could be terminated answers.
inline constexpr uint32_t kDumpRequestOffset = kTraceControlOffset + 8;
inline constexpr uint32_t kDumpPollPeriod = 16;
inline constexpr uint32_t kDumpWords = 64;
inline constexpr uint32_t kDumpStateWord = 3;
inline constexpr uint32_t kPusherDumpOffset = 6144 + 256;
inline constexpr uint32_t kReaderDumpOffset = 6144 + 512;
enum TraceWhere : uint32_t {
    kWhereRequestWait = 1,  // waiting for the next request slot
    kWhereServe,            // serving a request, between tensors
    kWherePlanWait,         // waiting for a tensor's block count
    kWhereTensor,           // in push_tensor or stage_tensor
    kWhereFinish,           // waiting for everything in flight (finish, land_all_passes)
    kWhereAbandon,          // the pusher's abandon
    kWhereLayoutWait,       // the reader's wait_for_pusher
    kWhereDrain,            // the pusher's drain
};
// An event's word: the low 22 bits of the kernel's cycle count, the event (3 bits), the receiver (2 bits), and a count
// (blocks) clipped to 31.
constexpr uint32_t trace_word(uint32_t cycle, uint32_t event, uint32_t receiver, uint32_t n) {
    return (cycle << 10) | (event << 7) | ((receiver & 3) << 5) | (n < 31 ? n : 31);
}
enum PusherTraceEvent : uint32_t {
    kTracePushLoop = 0,  // a pass of push_tensor's loop starts
    kTracePushHead,      // a run's write is issued, less its last packet (receiver, blocks)
    kTracePushTail,      // the newest run's last packet is issued
    kTracePushSent,      // a run's writes are seen to have left L1 (receiver)
    kTracePushCredit,    // that run is credited and its stage bytes published as pushed (receiver)
    kTracePushTensor,    // push_tensor starts
    kTracePushStep,      // TRACE=2 only: a step inside the pass (receiver, kTraceStep*)
    kTracePushWait,      // TIGHT_WAIT: the wait for a count or a sent run starts
};
// kTracePushStep's count.
enum PusherTraceStep : uint32_t {
    kTraceStepCredited = 1,  // credit_sent returned
    kTraceStepStaged,        // the receiver's staged count is read
    kTraceStepSpace,         // its ring space is known
    kTraceStepTailOut,       // the previous run's held-back packet is out of the way
    kTraceStepPlanned,       // the run is booked and the next one planned
    kTraceStepIdle,          // the pass neither credited nor wrote
    // TRACE=3 only, inside a write's issue.
    kTraceStepTagged,   // the flush tag is set for a last packet
    kTraceStepRegs,     // the write's registers are set
    kTraceStepIssued,   // the write is issued
    kTraceStepCounted,  // the NoC write counters are updated
};
enum ReaderTraceEvent : uint32_t {
    kTraceStageLoop = 0,  // a pass of stage_tensor's loop starts
    kTraceStageRead,      // a receiver's read is issued (receiver, blocks)
    kTraceStageLand,      // a pass is seen to have landed
    kTraceStageStaged,    // a landed read's bytes are published as staged (receiver)
    kTraceStageTensor,    // stage_tensor starts
};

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
