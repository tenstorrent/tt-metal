// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The Tensor prefetcher reader's loop: it stages weight blocks into the region's stage ring for the pusher
// (tensor_prefetcher_pusher.cpp) to send on to the receivers. Where a block comes from is a BlockSource, so a
// reader can stage from any source the NoC reads; tensor_prefetcher_reader.cpp reads DRAM banks.
//
// For each tensor of a PREFETCH slot the reader makes passes over every receiver, reading the next block
// of each one that has room in its share of the stage ring and a ready block, and skipping the rest. Each pass's
// reads carry one of the kernel's transaction ids, so up to one pass per id is in flight, across the tensors of a
// request and across back-to-back PREFETCH slots; passes land and are published in the order they were issued. Reading
// for whichever receiver has room, rather than draining one receiver's slab before starting the next, is what keeps a
// consumer that needs all of its receivers to progress together from deadlocking against a sender that is waiting on
// one of them.
//
// A receiver's share of the stage ring stays put from one tensor and request to the next as long as the receiver
// count does (tensor_prefetcher_fifo.hpp), so the reader runs on into the next tensor and queued PREFETCH slot while
// the pusher is still sending earlier blocks.
//
// A reader that is the first kernel in tensor_prefetcher_kernels() plans each tensor (kPlansBlocks): its source
// decides how many blocks each receiver gets, and the reader publishes that in the slot's plan. A reader further
// down follows the plan the first kernel published.
//
// A BlockSource has these members, `i` naming a receiver of the tensor's TensorStream:
//   void begin_request(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes, const uint32_t* lane_receivers)
//       Before the reader serves the tensors of `slot`, with each lane's receiver count as its pipe config gives it
//       for this slot (count_receivers).
//   uint32_t plan_blocks(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, const TensorStream& stream,
//                        uint32_t layout_offset, uint32_t read_trid)
//       Only in a planning reader: how many blocks each receiver gets of tensor `e` of `slot`, planned as
//       `stream` with deduplicated layout at `layout_offset`. GroupSelection (tensor_prefetcher_groups.h) picks a
//       grouped tensor's groups. Any reads it issues carry `read_trid` and it waits for them itself; of the reads in
//       flight, at most the oldest pass's carry that id too.
//   void begin_tensor(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, const TensorStream& stream,
//                     uint32_t layout_offset, uint32_t blocks)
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
    bench::set_where(tb::kWhereLayoutWait);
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

// The reader's state, kept from one tensor and request to the next.
struct ReaderState {
    static constexpr uint32_t kMaxPasses = TridQueue::kSlots;

    // Where each receiver's next read goes in its share of the stage ring, and where the next read to land went;
    // `land` trails `issue` by the reads in flight.
    StageCursor issue[fifo::kMaxReceivers];
    StageCursor land[fifo::kMaxReceivers];
    // Bytes of each receiver's share staged: published (`staged`), and counting the reads in flight (`issued`). And
    // the pusher's count for it as last read: it only grows, so the reader reads it again only when the count it has
    // does not leave room for the longest run it could read. The shared counts start at 0 (stage_counts), and this
    // kernel is the only one that adds to `staged`, so these start at 0 with them.
    uint32_t staged[fifo::kMaxReceivers] = {};
    uint32_t issued[fifo::kMaxReceivers] = {};
    uint32_t pushed_seen[fifo::kMaxReceivers] = {};
    // The passes in flight, possibly from earlier tensors or earlier queued PREFETCH slots: the receivers each one
    // reads for, how many blocks it reads for each, and how its tensor's blocks lie. Slot k's reads carry kTrids[k].
    uint32_t pass_receivers[kMaxPasses] = {};
    uint16_t pass_blocks[kMaxPasses][fifo::kMaxReceivers] = {};
    StageGeometry pass_geometry[kMaxPasses] = {};
    TridQueue queue;

    // Starts every share over, empty, for a new receiver count: nothing is in flight, and the pusher has sent
    // everything staged for every receiver. The pusher's counts as last read catch up too. A share's free bytes are
    // its size less their lag, which could be as much as a share of the old layout, more than a smaller new share.
    FORCE_INLINE void empty_shares() {
        for (uint32_t i = 0; i < fifo::kMaxReceivers; ++i) {
            issue[i].reset();
            land[i].reset();
            pushed_seen[i] = issued[i];
        }
    }
};
// The reader lives as long as fast dispatch does, and so does this.
inline ReaderState reader_state;
static_assert(TensorStream::kMaxRunBytes / fifo::kLineBytes <= 0xFFFF, "A pass counts a run's blocks in 16 bits");

// Whether a BlockSource has release(), which the reader calls with each receiver's bytes as a pass lands.
template <typename BlockSource, typename = void>
struct releases_blocks : std::false_type {};
template <typename BlockSource>
struct releases_blocks<BlockSource, std::void_t<decltype(std::declval<BlockSource&>().release(0u, 0u))>>
    : std::true_type {};

// Publishes every pass that has landed, oldest first; a staged count tells the pusher its blocks have landed.
// Returns whether any pass landed.
template <typename BlockSource>
FORCE_INLINE bool land_passes(ReaderState& state, BlockSource& source) {
    const uint32_t t0 = reader_profile.now();
    bool landed = false;
    Noc noc;
    while (state.queue.in_flight > 0 && noc.is_read_trid_flushed(kTrids[state.queue.oldest])) {
        const uint32_t slot = state.queue.oldest;
        const StageGeometry& geometry = state.pass_geometry[slot];
        reader_trace.log(tb::kTraceStageLand);
        for (uint32_t receivers = state.pass_receivers[slot]; receivers != 0; receivers &= receivers - 1) {
            const uint32_t i = __builtin_ctz(receivers);
            const uint32_t num_blocks = state.pass_blocks[slot][i];
            const uint32_t taken = state.land[i].run_bytes_taken(geometry, num_blocks);
            state.staged[i] += taken;
            state.land[i].place_run(geometry, num_blocks);
            stage_counts::add_staged(i, taken);
            reader_trace.log(tb::kTraceStageStaged, i);
            if constexpr (releases_blocks<BlockSource>::value) {
                source.release(i, num_blocks * geometry.block_bytes);
            }
        }
        state.queue.pop();
        landed = true;
    }
    reader_profile.add_since(tb::kStageLandCycles, t0);
    return landed;
}

// Termination: waits for every read in flight to land, without publishing it.
[[gnu::cold, gnu::noinline]] inline void abandon_passes(ReaderState& state) {
    for (uint32_t k = 0; k < ReaderState::kMaxPasses; ++k) {
        noc_async_read_barrier_with_trid(kTrids[k]);
    }
    state.queue.in_flight = 0;
}

// Waits for every read in flight to land and publishes it. False, with nothing in flight, if termination was
// requested first.
template <typename BlockSource>
[[gnu::cold, gnu::noinline]] bool land_all_passes(
    const FifoConsumer& requests, ReaderState& state, BlockSource& source) {
    bench::set_where(tb::kWhereFinish);
    WAYPOINT("TRLW");
    while (state.queue.in_flight > 0) {
        if (!land_passes(state, source) && requests.terminate_requested()) {
            abandon_passes(state);
            return false;
        }
    }
    WAYPOINT("TRLD");
    return true;
}

// Issues the reads of `blocks` blocks of one tensor for each receiver, publishing them as they land. Returns once
// every read is issued: the last ones may still be in flight, to land while the next tensor's or queued slot's reads
// go out. False if termination was requested first.
template <typename BlockSource>
[[gnu::hot, gnu::noinline]] bool stage_tensor(
    const FifoConsumer& requests,
    const TensorStream& stream,
    uint32_t max_run_blocks,
    uint32_t blocks,
    BlockSource& source,
    ReaderState& state) {
    uint32_t next_block[fifo::kMaxReceivers];
    for (uint32_t i = 0; i < stream.num_receivers; ++i) {
        next_block[i] = 0;
    }
    uint32_t to_issue = stream.num_receivers * blocks;
    bench::refresh_mode();
    bench::refresh_pmc();
    bench::set_where(tb::kWhereTensor);
    reader_trace.arm();
    reader_trace.log(tb::kTraceStageTensor);
    const uint32_t t_tensor = reader_profile.now();
    [[maybe_unused]] const uint32_t i_tensor = reader_profile.instret();
    [[maybe_unused]] const auto pmc_tensor = reader_profile.pmc();
    uint32_t idle_passes = 0;
    WAYPOINT("TRSW");
    while (to_issue > 0) {
        reader_profile.add(tb::kStageLoops);
        reader_trace.log(tb::kTraceStageLoop);
        bool progressed = land_passes(state, source);
        bool waiting_on_pusher = false;
        if (!state.queue.full()) {
            const uint32_t slot = state.queue.next();
            uint32_t reading = 0;
            for (uint32_t i = 0; i < stream.num_receivers; ++i) {
                if (next_block[i] == blocks) {
                    continue;
                }
                StageCursor& cursor = state.issue[i];
                const uint32_t first_taken = cursor.bytes_taken(stream);
                const uint32_t blocks_left = blocks - next_block[i];
                const uint32_t longest =
                    cursor.run_blocks(stream, blocks_left < max_run_blocks ? blocks_left : max_run_blocks);
                const uint32_t needed = cursor.run_bytes_taken(stream, longest);
                uint32_t free_bytes = stream.share_bytes - (state.issued[i] - state.pushed_seen[i]);
                if (free_bytes < needed) {
                    // Even if the pusher had pushed everything staged (unpushed == 0), free bytes cannot exceed
                    // share_bytes - (issued - staged). Skip the RoCC occupancy read when in-flight reads alone fill
                    // the share, or when pushed_seen has already caught up to staged.
                    const uint32_t max_possible_free = stream.share_bytes - (state.issued[i] - state.staged[i]);
                    if (max_possible_free < first_taken) {
                        waiting_on_pusher = true;
                        continue;
                    }
                    if (state.pushed_seen[i] != state.staged[i]) {
                        reader_profile.add(tb::kStagePushedReloads);
                        state.pushed_seen[i] = state.staged[i] - stage_counts::unpushed(i);
                        free_bytes = stream.share_bytes - (state.issued[i] - state.pushed_seen[i]);
                    }
                    if (free_bytes < first_taken) {
                        waiting_on_pusher = true;
                        continue;
                    }
                }
                if (!source.ready(i, next_block[i])) {
                    continue;
                }
                // A run: as many of the receiver's next blocks as fit in its free share bytes back to back.
                uint32_t num_blocks = 1;
                if constexpr (reads_runs<BlockSource>::value) {
                    num_blocks = 1 + blocks_in(free_bytes - first_taken, stream.block_footprint, longest - 1);
                    num_blocks = source.contiguous_blocks(i, next_block[i], num_blocks);
                }
                if (reading == 0) {
                    noc_async_read_set_trid(kTrids[slot]);
                }
                state.issued[i] += cursor.run_bytes_taken(stream, num_blocks);
                const uint32_t dst = stream.stage_addr(i, cursor.place_run(stream, num_blocks));
                const uint32_t t_read = reader_profile.now();
                if constexpr (reads_runs<BlockSource>::value) {
                    source.read(i, next_block[i], num_blocks, dst);
                } else {
                    source.read(i, next_block[i], dst);
                }
                reader_profile.add_since(tb::kStageReadIssueCycles, t_read);
                reader_profile.add(tb::kStageReads);
                reader_trace.log(tb::kTraceStageRead, i, num_blocks);
                state.pass_blocks[slot][i] = static_cast<uint16_t>(num_blocks);
                next_block[i] += num_blocks;
                to_issue -= num_blocks;
                reading |= 1u << i;
            }
            if (reading != 0) {
                reader_profile.add(tb::kStagePasses);
                state.pass_receivers[slot] = reading;
                state.pass_geometry[slot] = stream;
                state.queue.push();
                progressed = true;
            }
        }
        if (!progressed) {
            // Nothing landed and nothing to read. The waypoint says whether every id has a pass in flight (TRSL),
            // a receiver's share waits for the pusher to send what it holds (TRSP), or every unfinished receiver
            // waits for the block source (TRSB).
            reader_profile.add(tb::kStageIdleLoops);
            if (state.queue.full()) {
                reader_profile.add(tb::kStageQueueFullLoops);
                WAYPOINT("TRSL");
            } else if (waiting_on_pusher) {
                reader_profile.add(tb::kStageWaitPusherLoops);
                WAYPOINT("TRSP");
            } else {
                WAYPOINT("TRSB");
            }
            if (requests.terminate_requested_throttled(++idle_passes)) {
                land_all_passes(requests, state, source);
                return false;
            }
            continue;
        }
        idle_passes = 0;
        WAYPOINT("TRSW");
    }
    reader_profile.add_since(tb::kStageTensorCycles, t_tensor);
    reader_profile.add_since_instret(tb::kStageTensorInstret, i_tensor);
    reader_profile.add_since_pmc(tb::kStagePmc, pmc_tensor);
    reader_profile.publish();
    WAYPOINT("TRSD");
    return true;
}

// The stage-ring layout, kept across slots so consecutive PREFETCH slots with the same receiver count skip the
// divisions.
struct StageLayout {
    uint32_t num_receivers = 0;
    uint32_t ring_bytes = 0;
    uint32_t share_bytes = 0;
    uint32_t runs_per_share = 0;
    uint32_t run_bytes = 0;
};

// Stages every tensor of a PREFETCH slot, keeping reads in flight across tensors and into a queued PREFETCH slot.
// `layout` caches the stage-ring layout; a request for a different receiver count or ring size
// first drains in-flight passes and waits for the pusher to empty the ring. False if termination was requested.
template <typename BlockSource>
bool stage_request(
    const FifoConsumer& requests,
    volatile tt_l1_ptr fifo::SlotHeader* slot,
    StageLayout& layout,
    ReaderState& state,
    BlockSource& source) {
    const uint32_t num_lanes = slot->num_lanes;
    ASSERT(num_lanes > 0);
    const LanePage page0(slot, 0);
    volatile tt_l1_ptr TensorPrefetcherRequestHeader* header = page0.header();
    if (header->base.cmd_id != tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH) {
        return true;  // DRAIN is the pusher's alone.
    }
    const uint32_t t_request = reader_profile.now();
    const uint32_t t_req_boundary = t_request;
    // Publish any passes from the previous slot that have already landed before stalling on uncached slot loads.
    land_passes(state, source);
    const uint32_t num_tensors = header->prefetch.num_entries;
    if (num_tensors != 0) {
        uint32_t lane_receivers[TENSOR_PREFETCHER_LANES];
        const uint32_t num_receivers = count_receivers(slot, num_lanes, lane_receivers);
        const uint32_t ring_bytes = stage_ring_bytes();
        const uint32_t runs_per_share = stage_runs_per_share();
        uint32_t share_bytes = layout.share_bytes;
        if (num_receivers != layout.num_receivers || ring_bytes != layout.ring_bytes) {
            share_bytes = fifo::stage_share_bytes(ring_bytes, num_receivers);
        }
        if (num_receivers != layout.num_receivers || share_bytes != layout.share_bytes) {
            // Drain any in-flight reads from the old layout before waiting for the pusher and resetting shares.
            if (state.queue.in_flight > 0 && !land_all_passes(requests, state, source)) {
                return false;
            }
            if (!wait_for_pusher(requests, layout.num_receivers)) {
                return false;
            }
            layout.num_receivers = num_receivers;
            layout.ring_bytes = ring_bytes;
            layout.share_bytes = share_bytes;
            layout.runs_per_share = runs_per_share;
            layout.run_bytes = share_bytes / runs_per_share;
            state.empty_shares();
        } else {
            layout.ring_bytes = ring_bytes;
            if (runs_per_share != layout.runs_per_share) {
                layout.runs_per_share = runs_per_share;
                layout.run_bytes = share_bytes / runs_per_share;
            }
        }

        TensorStream stream;
        stream.num_receivers = num_receivers;
        stream.share_bytes = share_bytes;
        source.begin_request(slot, num_lanes, lane_receivers);

        uint32_t prev_layout_offset = ~0u;
        uint32_t max_run_blocks = 1;
        for (uint32_t e = 0; e < num_tensors; ++e) {
            const uint32_t t_boundary = e == 0 ? t_req_boundary : reader_profile.now();
            if (e > 0) {
                land_passes(state, source);
            }
            const uint32_t layout_offset = page0.entry(e)->layout_offset;
            if (layout_offset != prev_layout_offset) {
                volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout0 =
                    staged_layout(page0, layout_offset, share_bytes);
                stream.block_bytes = layout0->page_bytes_per_recv;
                stream.block_count = layout0->block_count;
                stream.block_footprint = fifo::stage_block_footprint(stream.block_bytes);
                stream.share_run_blocks =
                    layout.run_bytes < stream.block_footprint ? 1 : layout.run_bytes / stream.block_footprint;
                max_run_blocks =
                    reads_runs<BlockSource>::value ? std::min(stream.max_run_blocks(), stream.share_run_blocks) : 1;
                prev_layout_offset = layout_offset;
            }
            uint32_t blocks = 0;
            if constexpr (kPlansBlocks) {
                blocks = source.plan_blocks(slot, e, stream, layout_offset, kTrids[state.queue.next()]);
                *tensor_blocks(slot, e) = blocks;
            } else if (!wait_for_tensor_blocks(requests, slot, e, blocks)) {
                land_all_passes(requests, state, source);
                return false;
            }
            if (blocks == 0) {
                reader_profile.add_since(tb::kStageBoundaryCycles, t_boundary);
                continue;
            }
            source.begin_tensor(slot, e, stream, layout_offset, blocks);
            reader_profile.add_since(tb::kStageBoundaryCycles, t_boundary);
            if (!stage_tensor(requests, stream, max_run_blocks, blocks, source, state)) {
                return false;
            }
        }
    }
    // Keep passes in flight into a queued PREFETCH slot; otherwise land them all now.
    if (next_prefetch_slot(requests) != nullptr) {
        land_passes(state, source);
        reader_profile.add_since(tb::kStageRequestCycles, t_request);
        reader_trace.publish();
        return true;
    }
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
#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
    // TRACE_RING: copies the events out and fills in the reader's state for a dump (tensor_prefetcher_bench.hpp): the
    // passes in flight and the oldest one's slot, then 4 words for each of the first three receivers.
    bench::dump_offset = tb::kReaderDumpOffset;
    bench::fill_dump = [](uint32_t* state) {
        reader_trace.publish();
        *state++ = reader_state.queue.in_flight;
        *state++ = reader_state.queue.oldest;
        for (uint32_t i = 0; i < 3 && i < fifo::kMaxReceivers; ++i) {
            *state++ = reader_state.staged[i];
            *state++ = reader_state.issued[i];
            *state++ = reader_state.pushed_seen[i];
            *state++ = stage_counts::unpushed(i);
        }
    };
#endif
    serve_requests([&](const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        return stage_request(requests, slot, layout, reader_state, source);
    });
    if (reader_state.queue.in_flight > 0) {
        abandon_passes(reader_state);
    }
}

}  // namespace tensor_prefetcher
