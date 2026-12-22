// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Tensor prefetcher reader's loop: it stages weight blocks into the region's stage ring for the pusher
// (tensor_prefetcher_pusher.cpp) to send on to the receivers. Where a block comes from is a BlockSource, so a
// reader can stage from any source the NoC reads; tensor_prefetcher_reader.cpp reads DRAM banks.
//
// For each tensor of a PREFETCH slot the reader makes passes over the receivers that still have blocks to read. A
// pass reads, for each one, every run of its next blocks that fits in its share of the stage ring now, and skips a
// receiver whose share is full or whose next block is not ready. A run stops at the share's end and at what the
// source reads in one transfer, so blocks on both sides of either go out in the same pass and are published together:
// a pass costs the loop's fixed work once, whatever it reads. Each pass's reads carry one of the kernel's transaction
// ids, so up to one pass per id is in flight, across the tensors of a request; passes land and are published in the
// order they were issued. Reading for whichever receiver has room, rather than draining one receiver's slab before
// starting the next, is what keeps a consumer that needs all of its receivers to progress together from deadlocking
// against a sender that is waiting on one of them.
//
// A receiver's share of the stage ring stays put from one tensor and request to the next as long as the receiver
// count does (tensor_prefetcher_fifo.hpp), so the reader runs on into the next tensor while the pusher
// is still sending the last one's blocks.
//
// A reader that is the first kernel in tensor_prefetcher_kernels() plans each tensor (kPlansBlocks): its source
// decides how many blocks each receiver gets, and the reader publishes that in the slot's plan. A reader further
// down follows the plan the first kernel published.
//
// A BlockSource has these members, `i` naming a receiver of the tensor's TensorStream:
//   uint32_t plan_blocks(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, const TensorStream& stream,
//                        uint32_t read_trid)
//       Only in a planning reader: how many blocks each receiver gets of tensor `e` of `slot`, planned as
//       `stream`. GroupSelection (tensor_prefetcher_groups.h) picks a grouped tensor's groups. Any reads it
//       issues carry `read_trid` and it waits for them itself; of the reads in flight, at most the oldest pass's
//       carry that id too.
//   void begin_tensor(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, const TensorStream& stream,
//                     uint32_t blocks)
//       Before the reader stages `blocks` blocks of tensor `e` for each receiver.
//   bool ready(uint32_t i, uint32_t block)
//       Whether receiver `i`'s block `block` can be read now. A block that is not ready waits for a later
//       pass, as one whose receiver's share is still full does.
//   void read(uint32_t i, uint32_t block, uint32_t dst)
//       Issues the NoC reads that bring the block into L1 at `dst`, with the transaction id the reader set on the
//       read command buffer (noc_async_read does). The reader waits on that id before publishing the block.
// and optionally:
//   void release(uint32_t i, uint32_t bytes)
//       `bytes` more of receiver `i`'s source bytes, the oldest first, have landed in the stage ring, so the source
//       may reuse what they were read from. Called as each pass lands, which may be after the reader has begun a
//       later tensor of the request.
// and, to let the reader bring in several blocks of a receiver with one read, both of:
//   uint32_t contiguous_blocks(uint32_t i, uint32_t block, uint32_t max_blocks) const
//       How many blocks from `block`, at least 1 and at most `max_blocks`, one read() can bring in back to back,
//       every one of them ready. Only asked once ready(i, block) holds.
//   void read(uint32_t i, uint32_t block, uint32_t num_blocks, uint32_t dst)
//       read() for `num_blocks` blocks from `block`, which land back to back at `dst`.

#include <stdint.h>

#include <algorithm>
#include <type_traits>
#include <utility>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "api/debug/waypoint.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_bench.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_fifo_device.h"

namespace tensor_prefetcher {

namespace tb = tt::tt_metal::tensor_prefetcher_bench;
using bench::reader_profile;
using bench::reader_trace;

static_assert(fifo::kMaxReceivers <= 32, "A pass tracks its receivers in one 32-bit mask");

// Whether a BlockSource reads runs of blocks (contiguous_blocks and the four-argument read).
template <typename BlockSource, typename = void>
struct reads_runs : std::false_type {};
template <typename BlockSource>
struct reads_runs<BlockSource, std::void_t<decltype(std::declval<const BlockSource&>().contiguous_blocks(0u, 0u, 0u))>>
    : std::true_type {};

// Waits until the pusher has sent everything staged for receivers [0, num_receivers), so the stage ring
// may be laid out for a different receiver count. False if termination was requested first.
[[gnu::cold, gnu::noinline]] inline bool wait_for_pusher(const FifoConsumer& requests, uint32_t num_receivers) {
    WAYPOINT("TRPW");
    for (uint32_t i = 0; i < num_receivers; ++i) {
        while (stage_counts::unpushed(i) != 0) {
            if (requests.terminate_requested()) {
                return false;
            }
        }
    }
    WAYPOINT("TRPD");
    return true;
}

// Whether a BlockSource has release(), which the reader calls with each receiver's bytes as a pass lands.
template <typename BlockSource, typename = void>
struct releases_blocks : std::false_type {};
template <typename BlockSource>
struct releases_blocks<BlockSource, std::void_t<decltype(std::declval<BlockSource&>().release(0u, 0u))>>
    : std::true_type {};

// What release() needs of each pass in flight: the blocks it reads for each receiver, and their size. Empty for a
// source without release().
template <bool kReleases>
struct PassBlocks {};
template <>
struct PassBlocks<true> {
    uint16_t blocks[TridQueue::kSlots][fifo::kMaxReceivers] = {};
    uint32_t block_bytes[TridQueue::kSlots] = {};
};

// The reader's state, kept from one tensor and request to the next.
template <typename BlockSource>
struct ReaderState {
    static constexpr uint32_t kMaxPasses = TridQueue::kSlots;

    // One receiver's share of the stage ring as the reader sees it, together so that a visit touches one cache line
    // (the data-movement core's L1 D$ is 4 KiB).
    struct Share {
        // Where its next read goes in the share.
        StageCursor cursor;
        // Bytes of the share staged: counting the reads in flight (`issued`), and published (`staged`). And the
        // pusher's count for it as last read: it only grows, so the reader reads it again only when the count it has
        // does not leave room for the longest run it could read. The host zeroes the shared counts before launch, and
        // this kernel is the only writer of the staged one, so these start at 0 with them.
        uint32_t issued = 0;
        uint32_t staged = 0;
        uint32_t pushed_seen = 0;
        // While its next run waits for the pusher: the pusher's count that makes room for it.
        uint32_t pushed_needed = 0;
        // The next of the current tensor's blocks to read for it.
        uint32_t next_block = 0;
    };
    Share share[fifo::kMaxReceivers];
    // The passes in flight, possibly from earlier tensors of the request: the receivers each one reads for, and the
    // bytes of its share each one's reads take, in kLineBytes (the gaps blocks skip at the share's end included, as
    // the shared counts have them). Slot k's reads carry kTrids[k].
    uint32_t pass_receivers[kMaxPasses] = {};
    uint16_t pass_lines[kMaxPasses][fifo::kMaxReceivers] = {};
    [[no_unique_address]] PassBlocks<releases_blocks<BlockSource>::value> pass_blocks;
    TridQueue queue;

    // Starts every share over, empty, for a new receiver count: nothing is in flight, and the pusher has sent
    // everything staged for every receiver. The pusher's counts as last read catch up too. A share's free bytes are
    // its size less their lag, which could be as much as a share of the old layout, more than a smaller new share.
    FORCE_INLINE void empty_shares() {
        for (uint32_t i = 0; i < fifo::kMaxReceivers; ++i) {
            share[i].cursor.reset();
            share[i].pushed_seen = share[i].issued;
        }
    }
};
// The reader lives as long as fast dispatch does, and so does this.
template <typename BlockSource>
inline ReaderState<BlockSource> reader_state;
static_assert(stage_ring_capacity / fifo::kLineBytes <= 0xFFFF, "A pass counts a share's lines in 16 bits");
static_assert(TensorStream::kMaxRunBytes / fifo::kLineBytes <= 0xFFFF, "A pass counts a run's blocks in 16 bits");

// Publishes every pass that has landed, oldest first; a staged count tells the pusher its blocks have landed.
// Returns whether any pass landed.
template <typename BlockSource>
FORCE_INLINE bool land_passes(ReaderState<BlockSource>& state, BlockSource& source) {
    const uint32_t t0 = reader_profile.now();
    bool landed = false;
    Noc noc;
    while (state.queue.in_flight > 0 && noc.is_read_trid_flushed(kTrids[state.queue.oldest])) {
        const uint32_t slot = state.queue.oldest;
        reader_trace.log(tb::kTraceStageLand);
        for (uint32_t receivers = state.pass_receivers[slot]; receivers != 0; receivers &= receivers - 1) {
            const uint32_t i = __builtin_ctz(receivers);
            const uint32_t taken = state.pass_lines[slot][i] * fifo::kLineBytes;
            state.share[i].staged += taken;
            stage_counts::add_staged(i, taken);
            reader_trace.log(tb::kTraceStageStaged, i);
            if constexpr (releases_blocks<BlockSource>::value) {
                source.release(i, state.pass_blocks.blocks[slot][i] * state.pass_blocks.block_bytes[slot]);
            }
        }
        state.queue.pop();
        landed = true;
    }
    reader_profile.add_since(tb::kStageLandCycles, t0);
    return landed;
}

// land_passes for the steps between two tensors, out of line: they are not in the hot text.
template <typename BlockSource>
[[gnu::noinline]] void land_passes_between_tensors(ReaderState<BlockSource>& state, BlockSource& source) {
    land_passes(state, source);
}

// Waits for every read in flight to land and publishes it. False, with nothing in flight, if termination was
// requested first.
template <typename BlockSource>
[[gnu::cold, gnu::noinline]] bool land_all_passes(
    const FifoConsumer& requests, ReaderState<BlockSource>& state, BlockSource& source) {
    WAYPOINT("TRLW");
    while (state.queue.in_flight > 0) {
        if (!land_passes(state, source) && requests.terminate_requested()) {
            for (uint32_t k = 0; k < ReaderState<BlockSource>::kMaxPasses; ++k) {
                noc_async_read_barrier_with_trid(kTrids[k]);
            }
            state.queue.in_flight = 0;
            return false;
        }
    }
    WAYPOINT("TRLD");
    return true;
}

// How many turns of stage_tensor's wait pass between looks at the termination word. It is an uncached load (34
// cycles, during which the blocking D$ serves nothing else) and a turn is about as long, so termination waits.
inline constexpr uint32_t kWaitTurnsPerTerminationCheck = 256;

// Issues the reads of `blocks` blocks of one tensor for each receiver, publishing them as they land. Returns once
// every read is issued: the last ones may still be in flight, to land while the next tensor's reads go out. False if
// termination was requested first.
// The reader's response time, to the pusher freeing share bytes and to a read landing, is part of every run's
// turnaround. So it visits a receiver only when the receiver has something to read, and otherwise waits in a loop
// that asks only what can change that. Much of the rest is instruction fetch (the data-movement core's L1 I$ is
// 4 KiB), so this is a function of its own in the hot text, and what runs once per tensor or request stays out of it.
template <typename BlockSource>
[[gnu::hot, gnu::noinline]] bool stage_tensor(
    const FifoConsumer& requests,
    const TensorStream& stream,
    uint32_t blocks,
    BlockSource& source,
    ReaderState<BlockSource>& state) {
    constexpr bool kReadsRuns = reads_runs<BlockSource>::value;
    constexpr bool kReleases = releases_blocks<BlockSource>::value;
    const uint32_t num_receivers = stream.num_receivers;
    for (uint32_t i = 0; i < num_receivers; ++i) {
        state.share[i].next_block = 0;
    }
    // The receivers with blocks left to read.
    uint32_t todo = blocks == 0 || num_receivers == 0 ? 0 : 0xFFFFFFFFu >> (32 - num_receivers);
    // Of them, those whose next run waits for the pusher to send more of their share: Share::pushed_needed is the
    // pusher's count that makes room for it. A visit sets a receiver's bit and the wait clears it.
    uint32_t waiting = 0;
    // Of the receivers to visit, those whose pusher count the wait has just read.
    uint32_t fresh = 0;
    // The geometry by value: the loop stores to the shares between its uses, and a copy stays in registers.
    const StageGeometry geometry = stream;
    const uint32_t footprint = geometry.block_footprint;
    const uint32_t share_bytes = geometry.share_bytes;
    const uint32_t max_run_blocks = kReadsRuns ? std::min(stream.max_run_blocks(), stream.share_run_blocks) : 1;
    uint32_t wait_turns = 0;
    bench::refresh_mode();
    bench::refresh_pmc();
    reader_trace.arm();
    reader_trace.log(tb::kTraceStageTensor);
    const uint32_t t_tensor = reader_profile.now();
    [[maybe_unused]] const uint32_t i_tensor = reader_profile.instret();
    [[maybe_unused]] const auto pmc_tensor = reader_profile.pmc();
    WAYPOINT("TRSW");
    // The last tensor's passes that landed while this one was planned: the pusher has waited for them since.
    land_passes(state, source);
    while (todo != 0) {
        reader_profile.add(tb::kStageLoops);
        reader_trace.log(tb::kTraceStageLoop);
        // The receivers a visit found the block source not ready for. Nothing says when it will be.
        uint32_t blocked_on_source = 0;
        if (!state.queue.full() && (todo & ~waiting) != 0) {
            const uint32_t slot = state.queue.next();
            uint32_t reading = 0;
            for (uint32_t scan = todo & ~waiting; scan != 0; scan &= scan - 1) {
                const uint32_t i = __builtin_ctz(scan);
                auto& share = state.share[i];
                // Every run of the receiver's next blocks that fits in its free share bytes now.
                uint32_t taken = 0;
                [[maybe_unused]] uint32_t blocks_read = 0;
                // Once a visit: the pusher's count does not move far between two runs of one.
                bool reloaded = ((fresh >> i) & 1) != 0;
                do {
                    const uint32_t first_taken = share.cursor.bytes_taken(geometry);
                    const uint32_t blocks_left = blocks - share.next_block;
                    const uint32_t longest =
                        share.cursor.run_blocks(geometry, blocks_left < max_run_blocks ? blocks_left : max_run_blocks);
                    const uint32_t longest_taken = first_taken + (longest - 1) * footprint;
#if defined(TENSOR_PREFETCHER_BENCH_WHOLE_RUNS)
                    // Benchmarking: read a run only once all of it fits, so a share refills in the runs the cursor
                    // plans rather than in the pieces the pusher freed.
                    const uint32_t needed = longest_taken;
#else
                    const uint32_t needed = first_taken;
#endif
                    uint32_t free_bytes = share_bytes - (share.issued - share.pushed_seen);
                    if (free_bytes < longest_taken) {
                        if (!reloaded) {
                            reloaded = true;
                            reader_profile.add(tb::kStagePushedReloads);
                            share.pushed_seen = share.staged - stage_counts::unpushed(i);
                            free_bytes = share_bytes - (share.issued - share.pushed_seen);
                        }
                        if (free_bytes < needed) {
                            // free_bytes reaches `needed` when the pusher's count reaches this.
                            share.pushed_needed = share.issued + needed - share_bytes;
                            waiting |= 1u << i;
                            break;
                        }
                    }
                    if (!source.ready(i, share.next_block)) {
                        blocked_on_source |= 1u << i;
                        break;
                    }
                    // A run: as many of the receiver's next blocks as fit in its free share bytes back to back,
                    // dividing only when fewer than the longest fit.
                    uint32_t num_blocks = 1;
                    if constexpr (kReadsRuns) {
                        num_blocks = free_bytes >= longest_taken ? longest : 1 + (free_bytes - first_taken) / footprint;
                        num_blocks = source.contiguous_blocks(i, share.next_block, num_blocks);
                    }
                    const uint32_t run_taken = first_taken + (num_blocks - 1) * footprint;
                    share.issued += run_taken;
                    taken += run_taken;
                    const uint32_t dst =
                        stage_ring_base + i * share_bytes + share.cursor.place_run(geometry, num_blocks);
                    if (reading == 0 && taken == run_taken) {
                        // The pass's first read. Nothing else sets the read command buffer's id between passes.
                        noc_async_read_set_trid(kTrids[slot]);
                    }
                    const uint32_t t_read = reader_profile.now();
                    if constexpr (kReadsRuns) {
                        source.read(i, share.next_block, num_blocks, dst);
                    } else {
                        source.read(i, share.next_block, dst);
                    }
                    reader_profile.add_since(tb::kStageReadIssueCycles, t_read);
                    reader_profile.add(tb::kStageReads);
                    reader_trace.log(tb::kTraceStageRead, i, num_blocks);
                    share.next_block += num_blocks;
                    blocks_read += num_blocks;
                } while (share.next_block != blocks);
                if (share.next_block == blocks) {
                    todo &= ~(1u << i);
                }
                if (taken != 0) {
                    state.pass_lines[slot][i] = static_cast<uint16_t>(taken / fifo::kLineBytes);
                    if constexpr (kReleases) {
                        state.pass_blocks.blocks[slot][i] = static_cast<uint16_t>(blocks_read);
                    }
                    reading |= 1u << i;
                }
            }
            if (reading != 0) {
                reader_profile.add(tb::kStagePasses);
                state.pass_receivers[slot] = reading;
                if constexpr (kReleases) {
                    state.pass_blocks.block_bytes[slot] = geometry.block_bytes;
                }
                state.queue.push();
            }
            if (todo == 0) {
                break;
            }
        }
        fresh = 0;
        // Every receiver left now waits: for a pass to land and free its id (TRSL), for the pusher to send what its
        // share holds (TRSP), or for the block source (TRSB). A turn asks for the oldest pass's id, publishing the
        // pass if it has landed, and for each waiting receiver's count, and nothing else. Landing a pass frees no
        // share bytes, so only a wait for an id ends with it.
        const bool ids_full = state.queue.full();
        if (ids_full) {
            WAYPOINT("TRSL");
        } else if (waiting != 0) {
            WAYPOINT("TRSP");
        } else {
            WAYPOINT("TRSB");
        }
        for (;;) {
            if (land_passes(state, source) && ids_full) {
                break;
            }
            if (!ids_full) {
                for (uint32_t polled = waiting; polled != 0; polled &= polled - 1) {
                    const uint32_t i = __builtin_ctz(polled);
                    auto& share = state.share[i];
                    reader_profile.add(tb::kStagePushedReloads);
                    const uint32_t pushed = share.staged - stage_counts::unpushed(i);
                    if (static_cast<int32_t>(pushed - share.pushed_needed) >= 0) {
                        share.pushed_seen = pushed;
                        fresh |= 1u << i;
                    }
                }
                if (fresh != 0) {
                    waiting &= ~fresh;
                    break;
                }
            }
            reader_profile.add(tb::kStageIdleLoops);
            reader_profile.add(ids_full ? tb::kStageQueueFullLoops : tb::kStageWaitPusherLoops);
            if (++wait_turns == kWaitTurnsPerTerminationCheck) {
                wait_turns = 0;
                if (requests.terminate_requested()) {
                    land_all_passes(requests, state, source);
                    return false;
                }
            }
            if (!ids_full && blocked_on_source != 0) {
                break;
            }
        }
        WAYPOINT("TRSW");
    }
    reader_profile.add_since(tb::kStageTensorCycles, t_tensor);
    reader_profile.add_since_instret(tb::kStageTensorInstret, i_tensor);
    reader_profile.add_since_pmc(tb::kStagePmc, pmc_tensor);
    reader_profile.publish();
    WAYPOINT("TRSD");
    return true;
}

// How the stage ring is laid out: for how many receivers, and each one's share. Both are 0 before the first request.
struct StageLayout {
    uint32_t num_receivers = 0;
    uint32_t share_bytes = 0;

    bool fits(const TensorStream& stream) const {
        return stream.num_receivers == num_receivers && stream.share_bytes == share_bytes;
    }
};

// Stages every tensor of a PREFETCH slot, one tensor at a time, and returns once every block has landed.
// `layout` is how the stage ring is laid out; a request for a different receiver count, or after the host has
// changed the ring's size, first waits for the pusher to empty the ring. False if termination was requested.
template <typename BlockSource>
bool stage_request(
    const FifoConsumer& requests,
    volatile tt_l1_ptr fifo::SlotHeader* slot,
    StageLayout& layout,
    ReaderState<BlockSource>& state,
    BlockSource& source) {
    ASSERT(slot->num_lanes > 0);
    volatile tt_l1_ptr TensorPrefetcherRequestHeader* header = LanePage(slot, 0).header();
    if (header->base.cmd_id != tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH) {
        return true;  // DRAIN is the pusher's alone.
    }
    const uint32_t t_request = reader_profile.now();
    const uint32_t num_tensors = header->prefetch.num_entries;
    TensorStream stream;
    for (uint32_t e = 0; e < num_tensors; ++e) {
        const uint32_t t_boundary = reader_profile.now();
        plan_tensor(slot, e, stream);
#if !defined(TENSOR_PREFETCHER_BENCH_NO_BOUNDARY_LANDS)
        // Each step here reads the slot through the uncached alias, hundreds of cycles in all, and a pass that lands
        // meanwhile is one the pusher is waiting for.
        land_passes_between_tensors(state, source);
#endif
        if (!layout.fits(stream)) {
            // Every tensor of a request has the same receivers, and the ring's size changes only between requests,
            // so this is its first tensor.
            ASSERT(e == 0);
            if (!wait_for_pusher(requests, layout.num_receivers)) {
                return false;
            }
            layout = {.num_receivers = stream.num_receivers, .share_bytes = stream.share_bytes};
            state.empty_shares();
        }
        uint32_t blocks = 0;
        if constexpr (kPlansBlocks) {
            // The next pass's id: free, or the oldest pass's, which lands first anyway.
            blocks = source.plan_blocks(slot, e, stream, kTrids[state.queue.next()]);
            *tensor_blocks(slot, e) = blocks;
        } else if (!wait_for_tensor_blocks(requests, slot, e, blocks)) {
            land_all_passes(requests, state, source);
            return false;
        }
#if !defined(TENSOR_PREFETCHER_BENCH_NO_BOUNDARY_LANDS)
        land_passes_between_tensors(state, source);
#endif
        source.begin_tensor(slot, e, stream, blocks);
        reader_profile.add_since(tb::kStageBoundaryCycles, t_boundary);
        if (!stage_tensor(requests, stream, blocks, source, state)) {
            return false;
        }
    }
    // Nothing stays in flight past the request: the next one may lay the ring out for other receivers, or not come.
    const bool served = land_all_passes(requests, state, source);
    reader_profile.add_since(tb::kStageRequestCycles, t_request);
    reader_trace.publish();
    return served;
}

// Serves the request FIFO, staging every PREFETCH slot's blocks from `source`, until termination.
template <typename BlockSource>
void run_reader(BlockSource& source) {
#if defined(TENSOR_PREFETCHER_BENCH_MICRO) && defined(ARCH_QUASAR)
    bench::run_reader_micro();
#endif
    stage_counts::reset();
    StageLayout layout;
    serve_requests([&](const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        return stage_request(requests, slot, layout, reader_state<BlockSource>, source);
    });
}

}  // namespace tensor_prefetcher
