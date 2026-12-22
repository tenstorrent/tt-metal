// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device side of the request FIFO shared by the Tensor prefetcher kernels that fast dispatch runs on a
// dispatch engine. Layout: tt_metal/impl/buffers/tensor_prefetcher_fifo.hpp.
//
// Compile-time defines, which fast dispatch gives every one of those kernels (TensorPrefetcherKernel):
//   TENSOR_PREFETCHER_REGION_BASE        L1 base of the region
//   TENSOR_PREFETCHER_LANES              lanes per request slot (fifo::RegionLayout)
//   TENSOR_PREFETCHER_KERNEL_STATE_BYTES all the kernels' own state (fifo::RegionLayout)
//   TENSOR_PREFETCHER_STAGE_RING_SIZE    bytes of the region's stage ring; the host says how much of it the kernels
//                                        lay out (fifo::kStageRingBytesOffset)
//   TENSOR_PREFETCHER_KERNEL_INDEX       this kernel's index in tensor_prefetcher_kernels(): its FIFO consumer
//   TENSOR_PREFETCHER_STATE_BASE         L1 base of this kernel's own state, zeroed before launch
//   TENSOR_PREFETCHER_STATE_SIZE         bytes of this kernel's own state
//   TENSOR_PREFETCHER_TRID_OFFSET        where this kernel's NoC transaction ids start in the Tensor prefetcher's
//                                        range (dispatch_noc_trids::kTensorPrefetcher)
//   TENSOR_PREFETCHER_TRIDS              how many NoC transaction ids this kernel has (at least 1)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "api/debug/waypoint.h"
#include "internal/prefetcher_pipe_init.h"
#include "internal/risc_attribs.h"
#ifdef ARCH_QUASAR
#include "internal/tt-2xx/quasar/overlay/llk_intf_api.hpp"
#endif
#include "tt_metal/impl/buffers/tensor_prefetcher_bench.hpp"
#include "tt_metal/impl/buffers/tensor_prefetcher_fifo.hpp"
#include "tt_metal/impl/buffers/tensor_prefetcher_request.hpp"
#include "tt_metal/impl/dispatch/kernels/dispatch_noc_trids.hpp"

namespace tensor_prefetcher {

namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;

using tt::tt_metal::TensorPrefetcherEntry;
using tt::tt_metal::TensorPrefetcherLayoutMode;
using tt::tt_metal::TensorPrefetcherRequestHeader;
using tt::tt_metal::TensorPrefetcherTensorLayout;

// This kernel's NoC transaction ids, its range in dispatch_noc_trids.hpp. Each of its reads and writes carries one,
// so it waits on its own transactions instead of every untagged transaction on the dispatch engine, which includes
// the command queues' traffic, and it can wait on some of its transactions while others stay in flight.
inline constexpr dispatch_noc_trids::TridRange kTrids =
    dispatch_noc_trids::tensor_prefetcher_trids(TENSOR_PREFETCHER_TRID_OFFSET, TENSOR_PREFETCHER_TRIDS);
static_assert(kTrids.size() >= 1 && kTrids.end() <= dispatch_noc_trids::kTensorPrefetcher.end());

// Groups of this kernel's transactions in flight, one per id, retired in the order they were issued: slot k's
// transactions carry kTrids[k], and the oldest group is in slot `oldest`.
struct TridQueue {
#ifdef TENSOR_PREFETCHER_BENCH_IN_FLIGHT
    // Benchmarking: fewer groups in flight than this kernel has ids (tensor_prefetcher_bench.h).
    static constexpr uint32_t kSlots =
        TENSOR_PREFETCHER_BENCH_IN_FLIGHT < kTrids.size() ? TENSOR_PREFETCHER_BENCH_IN_FLIGHT : kTrids.size();
    static_assert(kSlots >= 1);
#else
    static constexpr uint32_t kSlots = kTrids.size();
#endif
    uint32_t oldest = 0;
    uint32_t in_flight = 0;

    FORCE_INLINE bool full() const { return in_flight == kSlots; }
    // The slot the next group goes in.
    FORCE_INLINE uint32_t next() const {
        const uint32_t k = oldest + in_flight;
        return k < kSlots ? k : k - kSlots;
    }
    FORCE_INLINE void push() { ++in_flight; }
    FORCE_INLINE void pop() {
        oldest = oldest + 1 == kSlots ? 0 : oldest + 1;
        --in_flight;
    }
};

// Every word in the region is shared with the host, the other kernels or the NoC, none of which snoop
// this core's data cache, so it is always accessed through the uncached L1 alias.
template <typename T>
FORCE_INLINE volatile tt_l1_ptr T* region_ptr(uint32_t region_base, uint32_t offset) {
#ifdef ARCH_QUASAR
    return reinterpret_cast<volatile tt_l1_ptr T*>(region_base + offset + MEM_L1_UNCACHED_BASE);
#else
    return reinterpret_cast<volatile tt_l1_ptr T*>(region_base + offset);
#endif
}

// One dispatch engine's region as a kernel sees it: its L1 base and its layout (both compile-time).
struct Region {
    uint32_t base = 0;
    fifo::RegionLayout layout;

    // Bytes of receiver `i`'s share of the stage ring the reader has staged, and the pusher has pushed (so the reader
    // may stage into them again), each counting the gaps that blocks skip at the end of the share.
    FORCE_INLINE volatile tt_l1_ptr uint32_t* staged(uint32_t i) const {
        return region_ptr<uint32_t>(base, layout.staged_offset() + i * fifo::kLineBytes);
    }
    FORCE_INLINE volatile tt_l1_ptr uint32_t* pushed(uint32_t i) const {
        return region_ptr<uint32_t>(base, layout.pushed_offset() + i * fifo::kLineBytes);
    }
    FORCE_INLINE volatile tt_l1_ptr fifo::SlotHeader* slot(uint32_t slot_count) const {
        return region_ptr<fifo::SlotHeader>(base, layout.slot_offset(slot_count));
    }
    constexpr uint32_t stage_ring_base() const { return base + layout.stage_ring_offset(); }
};

// This kernel's dispatch engine region and its parts.
inline constexpr Region region{
    .base = TENSOR_PREFETCHER_REGION_BASE,
    .layout = fifo::RegionLayout{
        .lanes = TENSOR_PREFETCHER_LANES, .kernel_state_bytes = TENSOR_PREFETCHER_KERNEL_STATE_BYTES}};
inline constexpr uint32_t stage_ring_base = region.stage_ring_base();
// The most stage ring bytes the region holds. The kernels lay out as many as the host says (stage_ring_bytes()).
inline constexpr uint32_t stage_ring_capacity = TENSOR_PREFETCHER_STAGE_RING_SIZE;

// What the reader and the pusher tell each other about a receiver's share of the stage ring: the bytes the reader has
// staged that the pusher has not yet pushed (sent on, so the reader may stage into them again), counting the gaps
// blocks skip at the share's end. The reader adds what lands, the pusher adds what it has pushed, and either reads the
// difference.
namespace stage_counts {
#ifdef ARCH_QUASAR
// A tile counter per receiver, in two of the dispatch engine's four groups of 16; nothing else on it uses them. The
// reader posts, the pusher acks, and the occupancy is the difference, each one access through the RoCC interface
// (10 cycles to read, against about 38 for an uncached L1 word). A counter counts kLineBytes units in 16 bits: shares,
// block footprints and end-of-share gaps are whole lines, and the ring is under 4 MiB.
static_assert(fifo::kMaxReceivers <= 2 * overlay::LLK_INTF_COUNTER_SIZE);
static_assert(stage_ring_capacity / fifo::kLineBytes <= 0xFFFF, "A tile counter counts a share's lines in 16 bits");
FORCE_INLINE constexpr uint64_t group(uint32_t i) { return i / overlay::LLK_INTF_COUNTER_SIZE; }
FORCE_INLINE constexpr uint64_t counter(uint32_t i) { return i % overlay::LLK_INTF_COUNTER_SIZE; }
// The first of the L1 words the other builds count in says the counters are reset. The host zeroes it before launch.
FORCE_INLINE volatile tt_l1_ptr uint32_t* ready_word() { return region.staged(0); }

// The reader, before it serves anything: every count to 0, then the word the pusher waits for.
FORCE_INLINE void reset() {
    for (uint32_t i = 0; i < fifo::kMaxReceivers; ++i) {
        overlay::fast_llk_intf_reset(group(i), counter(i));
        overlay::fast_llk_intf_set_capacity(group(i), counter(i), 0xFFFF);
    }
    // The counter writes must land before the pusher can see the word and read the counters (llk_intf_api.hpp).
    asm volatile("fence w, w" ::: "memory");
    *ready_word() = 1;
}
// The pusher, before it serves anything.
FORCE_INLINE bool ready() { return *ready_word() != 0; }
FORCE_INLINE void add_staged(uint32_t i, uint32_t bytes) {
    overlay::fast_llk_intf_inc_posted(group(i), counter(i), bytes / fifo::kLineBytes);
}
FORCE_INLINE void add_pushed(uint32_t i, uint32_t bytes) {
    overlay::fast_llk_intf_inc_acked(group(i), counter(i), bytes / fifo::kLineBytes);
}
FORCE_INLINE uint32_t unpushed(uint32_t i) {
    return static_cast<uint32_t>(overlay::fast_llk_intf_get_occupancy(group(i), counter(i))) * fifo::kLineBytes;
}
#else
// Two L1 words per receiver, each with one writer, which the host zeroes before launch.
FORCE_INLINE void reset() {}
FORCE_INLINE bool ready() { return true; }
FORCE_INLINE void add_staged(uint32_t i, uint32_t bytes) { *region.staged(i) = *region.staged(i) + bytes; }
FORCE_INLINE void add_pushed(uint32_t i, uint32_t bytes) { *region.pushed(i) = *region.pushed(i) + bytes; }
FORCE_INLINE uint32_t unpushed(uint32_t i) { return *region.staged(i) - *region.pushed(i); }
#endif
}  // namespace stage_counts

// How many runs the host has the kernels cut each receiver's share into (fifo::kStageRunsPerShareOffset), at least 1.
// Written with stage_ring_bytes(), and read as each tensor is planned.
FORCE_INLINE uint32_t stage_runs_per_share() {
    const uint32_t runs = *region_ptr<uint32_t>(region.base, fifo::kStageRunsPerShareOffset);
    ASSERT(runs > 0);
    return runs;
}

// The stage ring bytes the host has the kernels lay their shares out in, at most stage_ring_capacity. The host writes
// it only while the kernels are idle, so a kernel reads it as it plans a tensor.
FORCE_INLINE uint32_t stage_ring_bytes() {
    const uint32_t bytes = *region_ptr<uint32_t>(region.base, fifo::kStageRingBytesOffset);
    ASSERT(bytes <= stage_ring_capacity && bytes % fifo::kLineBytes == 0);
    return bytes;
}
inline constexpr uint32_t kernel_state_base = TENSOR_PREFETCHER_STATE_BASE;
inline constexpr uint32_t kernel_state_size = TENSOR_PREFETCHER_STATE_SIZE;

// Benchmarking (tensor_prefetcher_bench.h, TRACE_RING): a kernel answers the host's dump requests where it looks at the
// terminate word, and notes where it is.
namespace bench {
#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
[[gnu::cold, gnu::noinline]] void answer_dump_request(uint32_t request);
inline uint32_t where = 0;
inline uint32_t dump_polls = 0;
inline uint32_t dump_request_seen = 0;
FORCE_INLINE void set_where(uint32_t place) { where = place; }
FORCE_INLINE void poll_dump_request() {
    namespace tb = tt::tt_metal::tensor_prefetcher_bench;
    if ((++dump_polls & (tb::kDumpPollPeriod - 1)) == 0) {
        const uint32_t request = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            TENSOR_PREFETCHER_BENCH_AREA + tb::kDumpRequestOffset + MEM_L1_UNCACHED_BASE);
        if (request != dump_request_seen) {
            dump_request_seen = request;
            answer_dump_request(request);
        }
    }
}
#else
FORCE_INLINE void set_where(uint32_t) {}
FORCE_INLINE void poll_dump_request() {}
#endif
}  // namespace bench

// This kernel's view of the FIFO: it retires slots in order and publishes how many it has retired.
class FifoConsumer {
public:
    FORCE_INLINE FifoConsumer() :
        terminate_(region_ptr<uint32_t>(region.base, fifo::kTerminateOffset)),
        wr_(region_ptr<uint32_t>(region.base, fifo::kFifoWrOffset)),
        rd_(region_ptr<uint32_t>(region.base, fifo::fifo_rd_offset(TENSOR_PREFETCHER_KERNEL_INDEX))),
        rd_count_(*rd_) {}

    FORCE_INLINE bool terminate_requested() const {
        bench::poll_dump_request();
        return *terminate_ != 0;
    }

    // Polling the uncached terminate word costs an L1 round trip (~38 cycles). Checking every 32 idle passes keeps
    // shutdown reaction under ~1 us while keeping the active poll loop free of uncached stalls.
    static constexpr uint32_t kIdlePollPeriod = 32;
    static_assert((kIdlePollPeriod & (kIdlePollPeriod - 1)) == 0, "The idle pass count is masked, not divided");
    // terminate_requested(), checked only on every kIdlePollPeriod-th of a busy loop's idle passes (`idle_passes`
    // counts them, and the loop zeroes it whenever it makes progress).
    FORCE_INLINE bool terminate_requested_throttled(uint32_t idle_passes) const {
        return (idle_passes & (kIdlePollPeriod - 1)) == 0 && terminate_requested();
    }

    // Waits for the next unretired slot. Returns nullptr if termination was requested first.
    FORCE_INLINE volatile tt_l1_ptr fifo::SlotHeader* wait_for_slot() const {
        bench::set_where(tt::tt_metal::tensor_prefetcher_bench::kWhereRequestWait);
        WAYPOINT("TFW");
        while (*wr_ == rd_count_) {
            if (terminate_requested()) {
                return nullptr;
            }
        }
        WAYPOINT("TFD");
        return region.slot(rd_count_);
    }

    FORCE_INLINE void retire_slot() { *rd_ = ++rd_count_; }

    // The slot after the one being served, if the host has written it already; nullptr otherwise.
    FORCE_INLINE volatile tt_l1_ptr fifo::SlotHeader* next_slot() const {
        return *wr_ - rd_count_ > 1 ? region.slot(rd_count_ + 1) : nullptr;
    }

private:
    volatile tt_l1_ptr uint32_t* terminate_;
    volatile tt_l1_ptr uint32_t* wr_;
    volatile tt_l1_ptr uint32_t* rd_;
    uint32_t rd_count_;
};

// One lane's request page, read in place: each field is loaded through the slot's uncached alias when
// used, so a kernel's stack does not grow with the number of lanes a slot can carry.
class LanePage {
public:
    FORCE_INLINE LanePage(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t lane) :
        bytes_(
            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(slot) + fifo::kSlotPagesOffset +
            lane * fifo::kLanePageBytes) {}

    FORCE_INLINE volatile tt_l1_ptr TensorPrefetcherRequestHeader* header() const {
        return reinterpret_cast<volatile tt_l1_ptr TensorPrefetcherRequestHeader*>(bytes_);
    }
    // The words after the header: a PREFETCH page's entries, or a DRAIN page's target config pages.
    FORCE_INLINE volatile tt_l1_ptr uint32_t* body_words() const {
        return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bytes_ + sizeof(TensorPrefetcherRequestHeader));
    }
    FORCE_INLINE volatile tt_l1_ptr TensorPrefetcherEntry* entry(uint32_t e) const {
        return reinterpret_cast<volatile tt_l1_ptr TensorPrefetcherEntry*>(body_words()) + e;
    }
    // The tensor layout an entry names by its layout_offset: entries that share a layout share its offset.
    FORCE_INLINE volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout_at(uint32_t layout_offset) const {
        return reinterpret_cast<volatile tt_l1_ptr TensorPrefetcherTensorLayout*>(bytes_ + layout_offset);
    }

private:
    volatile tt_l1_ptr uint8_t* bytes_;
};

// The slot after the one `requests` is serving, if the host has written it already and it is a PREFETCH request;
// nullptr otherwise. A kernel may keep its transfers in flight into such a slot.
FORCE_INLINE volatile tt_l1_ptr fifo::SlotHeader* next_prefetch_slot(const FifoConsumer& requests) {
    volatile tt_l1_ptr fifo::SlotHeader* next = requests.next_slot();
    if (next == nullptr || next->command != fifo::kSlotRequest ||
        LanePage(next, 0).header()->base.cmd_id != tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH) {
        return nullptr;
    }
    return next;
}

// The receivers of the first `num_lanes` lanes of PREFETCH slot `slot`, numbered in lane order as TensorStream numbers
// them, from each lane's sender config page the host stamped into this core's L1. Stores each lane's count in
// `lane_receivers` when it is given. A pipe created after another is freed may take the same config page with a
// different receiver count, so a count read for one slot says nothing about the next.
FORCE_INLINE uint32_t
count_receivers(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes, uint32_t* lane_receivers = nullptr) {
    uint32_t total = 0;
    for (uint32_t l = 0; l < num_lanes; ++l) {
        const uint32_t receivers = experimental::load_prefetcher_pipe_config_word(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                LanePage(slot, l).header()->prefetch.target_config_page_addr),
            REMOTE_DFB_CFG_NUM_RECEIVERS);
        if (lane_receivers != nullptr) {
            lane_receivers[l] = receivers;
        }
        total += receivers;
    }
    ASSERT(total > 0 && total <= fifo::kMaxReceivers);
    return total;
}

// The layout at `layout_offset` of `page`'s tensors, as the kernels stage it: receiver-contiguous and batched, with
// blocks that fit a share of `share_bytes`. The host rejects other layouts for this placement and checks the fit at
// queue time.
FORCE_INLINE volatile tt_l1_ptr TensorPrefetcherTensorLayout* staged_layout(
    const LanePage& page, uint32_t layout_offset, [[maybe_unused]] uint32_t share_bytes) {
    volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_at(layout_offset);
    ASSERT(
        layout->layout_mode == static_cast<uint32_t>(TensorPrefetcherLayoutMode::ReceiverContiguous) &&
        layout->streaming == 0);
    ASSERT(layout->page_bytes_per_recv <= fifo::max_stage_block_bytes(share_bytes));
    return layout;
}

// The first kernel in tensor_prefetcher_kernels() plans each tensor of a PREFETCH slot: it reads the tensor's
// source and decides how many blocks each receiver gets, which it publishes in the slot's plan. Every later
// kernel follows that plan (wait_for_tensor_blocks) rather than derive it, so a group selector is read once.
inline constexpr bool kPlansBlocks = TENSOR_PREFETCHER_KERNEL_INDEX == 0;

// The word of `slot`'s plan that says how many blocks each receiver gets of tensor `e`.
FORCE_INLINE volatile tt_l1_ptr uint32_t* tensor_blocks(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e) {
    ASSERT(e < fifo::kMaxSlotTensors);
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
               reinterpret_cast<volatile tt_l1_ptr uint8_t*>(slot) + fifo::kSlotHeaderBytes) +
           e;
}

// Waits for the kernel that reads tensor `e` of `slot` from its source to plan how many blocks each receiver
// gets of it, and returns that count in `blocks`. `idle()` is the caller's own work while it waits, and returns
// whether it made progress; termination is checked only when it made none. False if termination was requested first.
template <typename Idle>
FORCE_INLINE bool wait_for_tensor_blocks(
    const FifoConsumer& requests,
    volatile tt_l1_ptr fifo::SlotHeader* slot,
    uint32_t e,
    uint32_t& blocks,
    Idle&& idle) {
    volatile tt_l1_ptr uint32_t* planned = tensor_blocks(slot, e);
    WAYPOINT("TBW");
    while ((blocks = *planned) == fifo::kTensorBlocksUnplanned) {
        if (!idle() && requests.terminate_requested()) {
            return false;
        }
    }
    WAYPOINT("TBD");
    return true;
}
FORCE_INLINE bool wait_for_tensor_blocks(
    const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, uint32_t& blocks) {
    return wait_for_tensor_blocks(requests, slot, e, blocks, [] { return false; });
}

// Waits until the signal slot a WAIT_SIGNAL page names reaches its count. The slots only grow and may wrap, so
// their difference is compared. False if termination was requested first.
FORCE_INLINE bool wait_for_signal(
    const FifoConsumer& requests, volatile tt_l1_ptr TensorPrefetcherRequestHeader* header) {
    volatile tt_l1_ptr uint32_t* signal =
        region_ptr<uint32_t>(region.base, fifo::signal_slot_offset(header->wait_signal.slot_index));
    const uint32_t count = header->wait_signal.wait_value;
    WAYPOINT("TSW");
    while (static_cast<int32_t>(*signal - count) < 0) {
        if (requests.terminate_requested()) {
            return false;
        }
    }
    WAYPOINT("TSD");
    return true;
}

// Puts this kernel's NoC command buffers back on id 0, as a command buffer's id must be 0 at kernel exit. Each
// keeps the last id given to it: the read command buffer the one the reader last read with, the write command
// buffer the one the pusher's last tagged write carried.
FORCE_INLINE void clear_noc_trids() {
    noc_async_read_set_trid(0);
    noc_async_write_set_trid(0);
}

// Retires every slot the host writes, as this kernel's FIFO consumer, until termination is requested.
// `serve_request(requests, slot)` handles a PREFETCH or DRAIN request slot and returns false if termination
// was requested before it finished. Every kernel waits out a WAIT_SIGNAL slot here, so no kernel reads or
// sends anything the requests after it name until the signal arrives.
template <typename ServeRequest>
FORCE_INLINE void serve_requests(ServeRequest&& serve_request) {
    // Every read this kernel issues carries one of its ids, which the read command buffer keeps until the next is set.
    noc_async_read_set_trid(kTrids[0]);
    FifoConsumer requests;
    while (volatile tt_l1_ptr fifo::SlotHeader* slot = requests.wait_for_slot()) {
        ASSERT(slot->num_lanes <= region.layout.lanes);
        switch (slot->command) {
            case fifo::kSlotNop: break;
            case fifo::kSlotRequest: {
                ASSERT(slot->num_lanes > 0);
                volatile tt_l1_ptr TensorPrefetcherRequestHeader* header = LanePage(slot, 0).header();
                const bool served = header->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_WAIT_SIGNAL
                                        ? wait_for_signal(requests, header)
                                        : serve_request(requests, slot);
                if (!served) {
                    clear_noc_trids();
                    return;
                }
                break;
            }
            default: ASSERT(false); break;
        }
        requests.retire_slot();
    }
    clear_noc_trids();
}

// How a tensor's blocks lie in a receiver's share of the stage ring.
struct StageGeometry {
    uint32_t block_bytes = 0;
    // Bytes of each receiver's share of the stage ring, set by the receiver count alone (fifo::stage_share_bytes).
    uint32_t share_bytes = 0;
    // Bytes each block takes in its receiver's share (fifo::stage_block_footprint).
    uint32_t block_footprint = 0;
};

// Benchmarking: the older pusher and reader variants (OLD_PUSHER, WRAP_PUSHER, READER_V2, READER_V3) plan each tensor
// with plan_tensor(), which the PR's own kernels do not use.
#if defined(TENSOR_PREFETCHER_BENCH_OLD_PUSHER) || defined(TENSOR_PREFETCHER_BENCH_WRAP_PUSHER) || \
    defined(TENSOR_PREFETCHER_BENCH_READER_V2) || defined(TENSOR_PREFETCHER_BENCH_READER_V3)
#define TENSOR_PREFETCHER_BENCH_PLAN_TENSOR
#endif

// How one tensor of a PREFETCH slot streams: every receiver of every lane, numbered in lane order. The
// kernels derive the same plan from the same slot, so a receiver number names the same stage share for all.
struct TensorStream : StageGeometry {
    uint32_t num_receivers = 0;
    // Blocks of each of the tensor's groups per receiver; a group selector decides how many groups arrive.
    uint32_t block_count = 0;
    // The most blocks one read or one write to a receiver moves: its 1/stage_runs_per_share() of a share.
    uint32_t share_run_blocks = 1;
#ifdef TENSOR_PREFETCHER_BENCH_PLAN_TENSOR
    uint8_t lane[fifo::kMaxReceivers];
    uint8_t receiver_in_lane[fifo::kMaxReceivers];
#endif

    // The L1 address `offset` bytes into receiver `i`'s share of the stage ring.
    uint32_t stage_addr(uint32_t i, uint32_t offset) const { return stage_ring_base + i * share_bytes + offset; }

    // The most blocks the kernels move in one NoC transfer: what fits in kMaxRunBytes, and at least one. Moving
    // small blocks together pays a transfer's fixed costs once for all of them; the cap keeps a run from holding
    // back its first block for long.
    uint32_t max_run_blocks() const { return max_run_blocks(block_bytes); }
    static uint32_t max_run_blocks(uint32_t block_bytes) {
        return block_bytes >= kMaxRunBytes ? 1 : kMaxRunBytes / block_bytes;
    }
#ifdef TENSOR_PREFETCHER_BENCH_MAX_RUN_BYTES
    static constexpr uint32_t kMaxRunBytes = TENSOR_PREFETCHER_BENCH_MAX_RUN_BYTES;
#else
    static constexpr uint32_t kMaxRunBytes = 256 * 1024;
#endif
};

// How many blocks of `footprint` bytes fit in `bytes`, at most `max_blocks`. Divides only when fewer than
// `max_blocks` fit: these sizes change from run to run, and a division costs tens of cycles on a data-movement core.
FORCE_INLINE uint32_t blocks_in(uint32_t bytes, uint32_t footprint, uint32_t max_blocks) {
    return bytes >= max_blocks * footprint ? max_blocks : bytes / footprint;
}

// Where one receiver's blocks go in its share of the stage ring. The reader keeps one per receiver, and the pusher
// places its runs by the same rule (plan_run in tensor_prefetcher_pusher.cpp); both place the same blocks in the same
// order, so they agree on every block's offset. Each starts its shares over when the receiver count changes, which
// happens only while the stage ring is empty.
class StageCursor {
public:
    // The bytes the next block takes: its footprint, and before it the end of the share if it does not fit there.
    FORCE_INLINE uint32_t bytes_taken(const StageGeometry& geometry) const {
        return (wraps(geometry) ? geometry.share_bytes - offset_ : 0) + geometry.block_footprint;
    }
    FORCE_INLINE void reset() { offset_ = 0; }

    // A run is blocks that lie back to back in the share, so one NoC transfer moves them. The most blocks, up to
    // `max_blocks`, a run from the next block can hold: the first may start the share over, and the run stops at
    // the share's end. Blocks lie back to back only when their footprint is their size.
    FORCE_INLINE uint32_t run_blocks(const StageGeometry& geometry, uint32_t max_blocks) const {
        if (geometry.block_footprint != geometry.block_bytes) {
            return 1;
        }
        return blocks_in(geometry.share_bytes - (wraps(geometry) ? 0 : offset_), geometry.block_footprint, max_blocks);
    }
    // The bytes a run of `num_blocks` from the next block takes (bytes_taken for its first block).
    FORCE_INLINE uint32_t run_bytes_taken(const StageGeometry& geometry, uint32_t num_blocks) const {
        return bytes_taken(geometry) + (num_blocks - 1) * geometry.block_footprint;
    }
    // Places a run of `num_blocks` (at most run_blocks) and returns its offset in the share.
    FORCE_INLINE uint32_t place_run(const StageGeometry& geometry, uint32_t num_blocks) {
        const uint32_t at = wraps(geometry) ? 0 : offset_;
        offset_ = at + num_blocks * geometry.block_footprint;
        return at;
    }

private:
    FORCE_INLINE bool wraps(const StageGeometry& geometry) const {
        return offset_ + geometry.block_footprint > geometry.share_bytes;
    }

    uint32_t offset_ = 0;
};

#ifdef TENSOR_PREFETCHER_BENCH_PLAN_TENSOR
// Plans tensor `e` of a PREFETCH slot. The host serializes one page per lane for the same tensors, so every
// lane agrees on the geometry and differs only in its bank, its receivers and their slabs.
FORCE_INLINE void plan_tensor(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, TensorStream& stream) {
    const uint32_t num_lanes = slot->num_lanes;
    stream.num_receivers = 0;
    for (uint32_t l = 0; l < num_lanes; ++l) {
        const LanePage page(slot, l);
        volatile tt_l1_ptr TensorPrefetcherEntry* entry = page.entry(e);
        volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_at(entry->layout_offset);
        // Receiver-contiguous and batched: the host rejects the rest for this placement.
        ASSERT(
            layout->layout_mode == static_cast<uint32_t>(TensorPrefetcherLayoutMode::ReceiverContiguous) &&
            layout->streaming == 0);
        const uint32_t block_bytes = layout->page_bytes_per_recv;
        const uint32_t block_count = layout->block_count;
        if (l == 0) {
            stream.block_bytes = block_bytes;
            stream.block_count = block_count;
        }
        ASSERT(stream.block_bytes == block_bytes && stream.block_count == block_count);
        // The lane's pipe receivers, from the sender config page the host stamped into this core's L1.
        const uint32_t lane_receivers = experimental::load_prefetcher_pipe_config_word(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page.header()->prefetch.target_config_page_addr),
            REMOTE_DFB_CFG_NUM_RECEIVERS);
        for (uint32_t r = 0; r < lane_receivers; ++r) {
            const uint32_t i = stream.num_receivers++;
            ASSERT(i < fifo::kMaxReceivers);
            stream.lane[i] = l;
            stream.receiver_in_lane[i] = r;
        }
    }
    stream.share_bytes = fifo::stage_share_bytes(stage_ring_bytes(), stream.num_receivers);
    stream.block_footprint = fifo::stage_block_footprint(stream.block_bytes);
    const uint32_t run_bytes = stream.share_bytes / stage_runs_per_share();
    stream.share_run_blocks = run_bytes < stream.block_footprint ? 1 : run_bytes / stream.block_footprint;
    // The host checks the fit at queue time.
    ASSERT(stream.block_bytes <= fifo::max_stage_block_bytes(stream.share_bytes));
}
#endif  // TENSOR_PREFETCHER_BENCH_PLAN_TENSOR

}  // namespace tensor_prefetcher
