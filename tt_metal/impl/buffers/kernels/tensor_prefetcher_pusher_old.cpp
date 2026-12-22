// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensor prefetcher pusher. Fast dispatch runs it on a dispatch engine beside the CQ kernels, paired with
// tensor_prefetcher_reader.cpp: the reader stages weight blocks from DRAM into this core's L1 and the
// pusher sends staged blocks on to the receivers. Every Tensor prefetcher kernel retires every request slot
// the host writes.
//
// The pusher serves whichever receivers have a block staged and room in their PrefetcherPipe rings, not
// the receivers in a fixed order: a consumer that needs all of its receivers to progress together would
// otherwise deadlock with a pusher stalled on one of them. Each write carries a run: as many of a receiver's staged
// blocks as lie back to back in the stage ring and fit in its pipe ring, up to half the ring, credited together. Each
// run carries one of the kernel's transaction ids, so up to one run per id is in flight, several to one receiver
// (each written after that receiver's runs not credited yet). Runs are credited in the order they were written, each
// as soon as its writes have left this core's L1, while later runs keep the NoC busy. Runs stay in flight from one
// tensor to the next, and from one request to the next when that request is queued already through the same pipes.
// Each lane of a request is one DRAM-bank sender endpoint, whose PrefetcherPipe sender state the host keeps in this
// core's L1.
//
// Defines: tensor_prefetcher_fifo_device.h.

#include <stdint.h>

#include <algorithm>
#include <new>
#include <optional>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/prefetcher_pipe.h"
#include "api/debug/assert.h"
#include "api/debug/waypoint.h"
#include "dev_mem_map.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_bench.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_fifo_device.h"

namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
namespace tb = tt::tt_metal::tensor_prefetcher_bench;
using experimental::DramSenderConfigPage;
using experimental::PrefetcherPipe;
using tensor_prefetcher::blocks_in;
using tensor_prefetcher::FifoConsumer;
using tensor_prefetcher::kTrids;
using tensor_prefetcher::LanePage;
using tensor_prefetcher::region;
using tensor_prefetcher::stage_ring_base;
namespace stage_counts = tensor_prefetcher::stage_counts;
using tensor_prefetcher::TensorStream;
using tensor_prefetcher::TridQueue;
using tensor_prefetcher::bench::pusher_profile;
using tensor_prefetcher::bench::pusher_trace;

static_assert(!tensor_prefetcher::kPlansBlocks, "The pusher sends what a kernel before it planned");

namespace {

// The ring geometry of one lane's pipe: every receiver of a lane has the same.
struct LaneRing {
    // Bytes a write may fill before the ring's end, and the whole allocation (one lap of credits).
    uint32_t usable_bytes = 0;
    uint32_t ring_bytes = 0;
    // Units (L1_ALIGNMENT bytes) a write that reaches usable_bytes is credited beyond its payload.
    uint32_t gap_units = 0;
    // Units in the whole ring.
    uint32_t total_units = 0;
};

// Everything the pusher's per-run path touches for one receiver, in one cache line: the data-movement core's L1 D$
// is 4 KiB, and a run reads and writes all of it. The ring fields are set from the receiver's pipe whenever LanePipes
// is built, and written back to the pipe when it is destroyed (PrefetcherPipe::ReceiverRing describes the protocol
// they keep); the stage fields last for as long as the stage ring's layout does.
struct alignas(64) Rx {
    // NoC addresses of the receiver's ring base and of its sent count, the credit atomic's target.
    uint64_t ring_noc_addr = 0;
    uint64_t sent_noc_addr = 0;
    // L1 address of this core's acked word for the receiver, cached (PrefetcherPipe::ReceiverRing says when that
    // copy is current).
    uint32_t acked_addr = 0;
    // Units credited (the pipe's sent word), the acked count as last read (it only grows, so an old one undercounts
    // the free space), and units written and not credited yet.
    uint32_t sent = 0;
    uint32_t acked_seen = 0;
    uint32_t inflight_units = 0;
    // Ring offset the next write starts at: after every run in flight.
    uint32_t next_offset = 0;
    // Bytes of the receiver's share of the stage ring written (runs in flight counted), and pushed (runs credited,
    // which the reader may stage into again).
    uint32_t written = 0;
    uint32_t pushed = 0;
    // The next run, planned when the last one was written (plan_run): where in the share it starts (as StageCursor
    // places it), the bytes before the share's end it skips to start there, the staged bytes past `written` it needs
    // to carry all of its blocks, and that block count.
    uint32_t run_at = 0;
    uint32_t run_skip = 0;
    uint32_t run_need = 0;
    uint16_t run_blocks = 0;
    // The most blocks one run carries (LanePipes::max_run_blocks), the receiver's lane, and its runs in flight.
    uint16_t max_run_blocks = 0;
    uint8_t lane = 0;
    uint8_t runs = 0;
};
static_assert(sizeof(Rx) == 64, "A receiver's per-run state is one cache line");

// The PrefetcherPipe of each lane, alive for a run of tensors with the same block size. Constructing one applies
// that block size to the pipe; destroying it persists the pipe's cursors for the next request. While it is alive the
// pusher writes and credits the receivers itself, through the Rx records it fills in (PrefetcherPipe::receiver_ring).
class LanePipes {
public:
    LanePipes(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes, uint32_t entry_size, Rx* rx) :
        rx_(rx), entry_size_(entry_size), num_lanes_(num_lanes) {
        // One thread owns every receiver: the Rx records are not partitioned between threads.
        ASSERT(get_num_threads() == 1);
        const uint32_t transfer_blocks = TensorStream::max_run_blocks(entry_size);
        uint32_t i = 0;
        for (uint32_t l = 0; l < num_lanes_; ++l) {
            const uint32_t config_page_addr = LanePage(slot, l).header()->prefetch.target_config_page_addr;
            config_page_addr_[l] = config_page_addr;
            new (&storage_[l]) PrefetcherPipe(DramSenderConfigPage{config_page_addr}, entry_size);
            PrefetcherPipe& pipe = (*this)[l];
            const uint32_t ring_entries = pipe.ring_entries();
            const uint32_t half_ring = ring_entries < 2 ? 1 : ring_entries / 2;
            const uint32_t max_run = half_ring < transfer_blocks ? half_ring : transfer_blocks;
            // The lanes' receivers in lane order, as TensorStream numbers them.
            const uint32_t num_receivers = pipe.num_receivers();
            for (uint32_t r = 0; r < num_receivers; ++r, ++i) {
                ASSERT(i < fifo::kMaxReceivers);
                const PrefetcherPipe::ReceiverRing ring = pipe.receiver_ring(r, Noc{});
                if (r == 0) {
                    lane_ring_[l] = {
                        .usable_bytes = ring.usable_bytes,
                        .ring_bytes = ring.ring_bytes,
                        .gap_units = (ring.ring_bytes - ring.usable_bytes) / L1_ALIGNMENT,
                        .total_units = ring.ring_bytes / L1_ALIGNMENT};
                }
                Rx& x = rx[i];
                x.ring_noc_addr = ring.ring_noc_addr;
                x.sent_noc_addr = ring.sent_noc_addr;
                x.acked_addr = ring.acked_addr;
                x.sent = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring.sent_addr);
                x.acked_seen = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring.acked_addr);
                x.inflight_units = 0;
                x.next_offset = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring.cursor_addr);
                x.max_run_blocks = static_cast<uint16_t>(max_run);
                x.lane = static_cast<uint8_t>(l);
                x.runs = 0;
            }
        }
    }
    LanePipes(const LanePipes&) = delete;
    LanePipes& operator=(const LanePipes&) = delete;
    // Writes each receiver's sent count and cursor back to its pipe, which persists them. Runs still in flight (at
    // termination) are not credited, so the cursor goes back over them.
    ~LanePipes() {
        uint32_t i = 0;
        for (uint32_t l = 0; l < num_lanes_; ++l) {
            PrefetcherPipe& pipe = (*this)[l];
            const uint32_t ring_bytes = lane_ring_[l].ring_bytes;
            for (uint32_t r = 0; r < pipe.num_receivers(); ++r, ++i) {
                const PrefetcherPipe::ReceiverRing ring = pipe.receiver_ring(r, Noc{});
                const Rx& x = rx_[i];
                // next_offset is 0, not ring_bytes, after a write that reached the ring's end.
                uint32_t cursor = x.next_offset + ring_bytes - x.inflight_units * L1_ALIGNMENT;
                if (cursor >= ring_bytes) {
                    cursor -= ring_bytes;
                }
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring.sent_addr) = x.sent;
                *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ring.cursor_addr) = cursor;
            }
            pipe.~PrefetcherPipe();
        }
    }
    PrefetcherPipe& operator[](uint32_t l) { return *std::launder(reinterpret_cast<PrefetcherPipe*>(&storage_[l])); }
    const LaneRing& lane_ring(uint32_t l) const { return lane_ring_[l]; }
    uint32_t entry_size() const { return entry_size_; }
    // Whether PREFETCH slot `slot` goes through these pipes: the same pipe for each of its lanes.
    bool carries(volatile tt_l1_ptr fifo::SlotHeader* slot) const {
        if (slot->num_lanes != num_lanes_) {
            return false;
        }
        for (uint32_t l = 0; l < num_lanes_; ++l) {
            if (LanePage(slot, l).header()->prefetch.target_config_page_addr != config_page_addr_[l]) {
                return false;
            }
        }
        return true;
    }

private:
    struct alignas(PrefetcherPipe) Storage {
        uint8_t bytes[sizeof(PrefetcherPipe)];
    };
    Storage storage_[TENSOR_PREFETCHER_LANES];
    Rx* rx_ = nullptr;
    LaneRing lane_ring_[TENSOR_PREFETCHER_LANES];
    uint32_t config_page_addr_[TENSOR_PREFETCHER_LANES];
    uint32_t entry_size_ = 0;
    uint32_t num_lanes_ = 0;
};

constexpr uint32_t kMaxRuns = TridQueue::kSlots;

// A run in flight: written to its receiver and not credited yet.
struct Run {
    uint32_t receiver = 0;
    // The units crediting it takes in the receiver's ring, and the receiver's pushed count once it has left: the
    // bytes of its share written up to and including this run.
    uint32_t units = 0;
    uint32_t pushed = 0;
};

// A write's flush-tagged last packet, held back so the rest of its payload streams while the pusher credits and plans
// (PrefetcherPipe::issue_flush_tagged says why the tag goes on a transfer of its own).
struct HeldTail {
    uint64_t dst = 0;
    uint32_t src = 0;
    uint32_t len = 0;
    uint32_t trid = 0;
    bool pending = false;
};

// LEAN: packets written and not yet added to the NoC write counters. Those counters are firmware data that every
// data-movement core of the engine shares, in one cache line with the read counter and the bank tables, so a core
// that adds to them per write takes that line from whichever core touched it last (the reader, for every read).
inline uint32_t uncounted_write_packets = 0;

// Adds a write's packets to the NoC write counters: now, or (LEAN) when count_writes is next called. Both counters
// move together, as for any write that carries a transaction id.
FORCE_INLINE void count_write(uint32_t len) {
    const uint32_t num_packets = (len + NOC_OVERLAY_MAX_BYTES_IN_PACKET - 1) / NOC_OVERLAY_MAX_BYTES_IN_PACKET;
    if constexpr (tensor_prefetcher::bench::kLeanCounters) {
        uncounted_write_packets += num_packets;
    } else {
        noc_nonposted_writes_num_issued[noc_index] += num_packets;
        noc_nonposted_writes_acked[noc_index] += num_packets;
    }
}

// LEAN: brings the NoC write counters up to date. Called wherever the pusher stops issuing writes for a while, so a
// barrier on another core that compares them with the NoC's own counts never waits on a pusher that is itself
// waiting.
FORCE_INLINE void count_writes() {
    if constexpr (tensor_prefetcher::bench::kLeanCounters) {
        if (uncounted_write_packets != 0) {
            noc_nonposted_writes_num_issued[noc_index] += uncounted_write_packets;
            noc_nonposted_writes_acked[noc_index] += uncounted_write_packets;
            uncounted_write_packets = 0;
        }
    }
}

// Sets the write command buffer's registers that are the same for every write_with_trid: the transaction type and
// the request and response VCs. They hold until another write on this buffer sets them, and in the pusher only
// write_with_trid writes on it, so push_tensor sets them once per tensor and each write sets only what changes.
FORCE_INLINE void prepare_writes() {
#if !defined(NOC_API_V1)
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MISC_REG_OFFSET / 8, CMD_BUF_MISC_WRITE_TRANS);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8, NOC_UNICAST_WRITE_VC);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_WR_RESP_VC);
#endif
}

// A NoC write of `len` bytes from this core's L1 to `dst`, tagged `trid`, on the write command buffer and
// NOC_UNICAST_WRITE_VC: what Noc::async_write<NocOptions::TXN_ID> issues, less the registers prepare_writes set.
FORCE_INLINE void write_with_trid(uint32_t src, uint64_t dst, uint32_t len, uint32_t trid) {
    DEBUG_SANITIZE_NOC_TXN_ID(noc_index, trid);
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc_index, dst, src, len);
#if defined(NOC_API_V1) || defined(TENSOR_PREFETCHER_BENCH_ISSUE_FULL)
    ncrisc_noc_fast_write_any_len<noc_mode, true>(
        noc_index, write_cmd_buf, src, dst, len, NOC_UNICAST_WRITE_VC, false, false, 1, true, false, trid);
#else
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_TR_ID_REG_OFFSET / 8, trid);
#if defined(NOC_API_V3)
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8, noc_v3_local_operand(src));
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, dst);
#else
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8, src);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, static_cast<uint32_t>(dst));
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf,
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_COORD_REG_OFFSET / 8,
        static_cast<uint32_t>(dst >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
#endif
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8, len);
    if constexpr (tensor_prefetcher::bench::kTraceIssue) {
        pusher_trace.log(tb::kTracePushStep, 0, tb::kTraceStepRegs);
    }
    __builtin_riscv_ttrocc_cmdbuf_issue_trans(write_cmd_buf);
    if constexpr (tensor_prefetcher::bench::kTraceIssue) {
        pusher_trace.log(tb::kTracePushStep, 0, tb::kTraceStepIssued);
    }
    count_write(len);
    if constexpr (tensor_prefetcher::bench::kTraceIssue) {
        pusher_trace.log(tb::kTracePushStep, 0, tb::kTraceStepCounted);
    }
#endif
}

#if !defined(NOC_API_V1)
// LEAN: the `len` bytes that follow what the last write_with_trid moved, to the same core with the same id: only the
// source, the address in that core and the length differ, and the command buffer keeps its other registers.
FORCE_INLINE void write_after_head(uint32_t src, uint64_t dst, uint32_t len) {
#if defined(NOC_API_V3)
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8, noc_v3_local_operand(src));
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, dst);
#else
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8, src);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, static_cast<uint32_t>(dst));
#endif
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8, len);
    __builtin_riscv_ttrocc_cmdbuf_issue_trans(write_cmd_buf);
    count_write(len);
}
#endif

// The pusher, which lives as long as the kernel does. Its runs stay in flight from one tensor to the next, and from
// one request to the next when that request is already queued through the same pipes, so a tensor's last runs leave
// while the next tensor's first ones go out; it waits for them all (finish) only before anything that needs the
// pipes idle or rebuilt.
class Pusher {
public:
    // Serves one request slot. False if termination was requested first.
    // Per request, so cold: see push_tensor.
    [[gnu::cold]] bool serve(const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        const uint32_t num_lanes = slot->num_lanes;
        ASSERT(num_lanes > 0);
        volatile tt_l1_ptr tt::tt_metal::TensorPrefetcherRequestHeader* header = LanePage(slot, 0).header();
        if (header->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_DRAIN) {
            // A drain opens its own view of each pipe, so this one's must be closed first.
            if (!finish(requests)) {
                return false;
            }
            for (uint32_t l = 0; l < num_lanes; ++l) {
                if (!drain(requests, LanePage(slot, l))) {
                    return false;
                }
            }
            return true;
        }
        ASSERT(header->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH);
        if (pipes_ && !pipes_->carries(slot) && !finish(requests)) {
            return false;
        }
        const uint32_t t_request = pusher_profile.now();
        const uint32_t num_tensors = header->prefetch.num_entries;
        TensorStream stream;
        for (uint32_t e = 0; e < num_tensors; ++e) {
            const uint32_t t_boundary = pusher_profile.now();
            tensor_prefetcher::plan_tensor(slot, e, stream);
            if (stream.num_receivers != layout_receivers_ || stream.share_bytes != layout_share_bytes_) {
                // Every tensor of a request has the same receivers, and the ring's size changes only between
                // requests, so this is its first tensor. The reader lays the stage ring out for them only once it is
                // empty, and starts each share over, as the pusher does here.
                ASSERT(e == 0);
                if (!finish(requests)) {
                    return false;
                }
                layout_receivers_ = stream.num_receivers;
                layout_share_bytes_ = stream.share_bytes;
                for (uint32_t i = 0; i < fifo::kMaxReceivers; ++i) {
                    rx_[i].run_at = 0;
                    rx_[i].run_skip = 0;
                }
            }
            // As many blocks as the first kernel planned, which a group selector may make fewer than the tensor holds.
            uint32_t blocks = 0;
            prepare_writes();
            issue_tail();
            count_writes();
            tensor_prefetcher::bench::set_where(tb::kWherePlanWait);
            const uint32_t t_plan = pusher_profile.now();
            if (!tensor_prefetcher::wait_for_tensor_blocks(requests, slot, e, blocks, [&] { return credit_sent(); })) {
                abandon();
                return false;
            }
            pusher_profile.add_since(tb::kPushPlanWaitCycles, t_plan);
            // A selector that picks no group leaves nothing to send, and the pipes keep the entry size they had.
            if (blocks == 0) {
                continue;
            }
            if (!pipes_ || pipes_->entry_size() != stream.block_bytes) {
                if (!finish(requests)) {
                    return false;
                }
                pipes_.emplace(slot, num_lanes, stream.block_bytes, rx_);
            }
            pusher_profile.add_since(tb::kPushBoundaryCycles, t_boundary);
            if (!push_tensor(requests, stream, blocks)) {
                return false;
            }
        }
        // The runs stay in flight only if the next request is queued already and goes through these pipes; anything
        // else (a signal to wait for, a drain, nothing queued yet) may depend on the receivers having them all.
        // carries() also checks the slot has lanes, so its first page's header is there to read.
        volatile tt_l1_ptr fifo::SlotHeader* next = requests.next_slot();
        const bool next_continues =
            next != nullptr && next->command == fifo::kSlotRequest && pipes_ && pipes_->carries(next) &&
            LanePage(next, 0).header()->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH;
        const bool served = next_continues || finish(requests);
        pusher_profile.add_since(tb::kPushRequestCycles, t_request);
        pusher_trace.publish();
        return served;
    }

    // Credits every run in flight and closes the pipes, which persists their cursors. False if termination was
    // requested first.
    [[gnu::cold, gnu::noinline]] bool finish(const FifoConsumer& requests) {
        tensor_prefetcher::bench::set_where(tb::kWhereFinish);
        prepare_writes();
        issue_tail();
        count_writes();
        WAYPOINT("TPFW");
        while (queue_.in_flight > 0) {
            if (!credit_sent() && requests.terminate_requested()) {
                abandon();
                return false;
            }
        }
        WAYPOINT("TPFD");
        pipes_.reset();
        return true;
    }

    // At termination: waits for every write to leave and closes the pipes without crediting what is in flight.
    [[gnu::cold, gnu::noinline]] void abandon() {
        tensor_prefetcher::bench::set_where(tb::kWhereAbandon);
        prepare_writes();
        issue_tail();
        count_writes();
        for (uint32_t k = 0; k < kMaxRuns; ++k) {
            noc_async_write_flushed_with_trid(kTrids[k]);
        }
        queue_.in_flight = 0;
        pipes_.reset();
    }

#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
    // TRACE_RING: copies the events out and fills in the pusher's state for a dump (tensor_prefetcher_bench.hpp): the
    // run queue, the held-back packet, the layout, then 12 words for each of the first three receivers, then two
    // more for each.
    void fill_dump(uint32_t* state) const {
        pusher_trace.publish();
        *state++ = queue_.in_flight;
        *state++ = queue_.oldest;
        *state++ = tail_.pending ? 1 : 0;
        *state++ = uncounted_write_packets;
        *state++ = layout_receivers_;
        *state++ = layout_share_bytes_;
        const uint32_t receivers = layout_receivers_ < 3 ? layout_receivers_ : 3;
        for (uint32_t i = 0; i < receivers; ++i) {
            const Rx& x = rx_[i];
            *state++ = x.sent;
            *state++ = x.acked_seen;
            *state++ = x.inflight_units;
            *state++ = x.next_offset;
            *state++ = x.written;
            *state++ = x.pushed;
            *state++ = x.run_at;
            *state++ = x.run_skip;
            *state++ = x.run_need;
            *state++ = x.run_blocks;
            *state++ = x.runs;
            *state++ = stage_counts::unpushed(i);
        }
        // Each receiver's acked count now, through the cache and from L1: how far it has popped.
        for (uint32_t i = 0; i < receivers; ++i) {
            *state++ = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx_[i].acked_addr);
            *state++ = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx_[i].acked_addr + MEM_L1_UNCACHED_BASE);
        }
    }
#endif

private:
    // Credits the runs whose writes have left this core's L1, in the order they were written, which is the order
    // their receivers' cursors take them in. Each run's last packet carries the NoC flush tag, so its receiver commits
    // the run before the credit. Leaving L1 is also what frees the run's stage bytes. Returns whether any was credited.
    [[gnu::hot, gnu::noinline]] bool credit_sent() {
        const uint32_t t0 = pusher_profile.now();
        bool credited = false;
        // The newest run waits for its held-back last packet (issue_tail) before it can leave.
        const uint32_t held_back = tail_.pending ? 1 : 0;
        while (queue_.in_flight > held_back &&
               ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, kTrids[queue_.oldest])) {
            const Run& run = runs_[queue_.oldest];
            Rx& x = rx_[run.receiver];
            pusher_trace.log(tb::kTracePushSent, run.receiver);
            // The pipe's credit (PrefetcherPipe::ReceiverRing). Its sent and cursor words are written back once, when
            // LanePipes closes: nothing reads them while it is open.
            x.sent += run.units;
            [[maybe_unused]] const uint32_t t_atomic = pusher_profile.now();
            noc_fast_atomic_increment<noc_mode>(
                noc_index,
                write_at_cmd_buf,
                x.sent_noc_addr,
                NOC_UNICAST_WRITE_VC,
                run.units,
                31 /*wrap*/,
                false /*linked*/,
                true /*posted*/,
                MEM_NOC_ATOMIC_RET_VAL_ADDR);
            pusher_profile.add_since(tb::kPushCreditAtomicCycles, t_atomic);
            x.inflight_units -= run.units;
            --x.runs;
            stage_counts::add_pushed(run.receiver, run.pushed - x.pushed);
            x.pushed = run.pushed;
            pusher_trace.log(tb::kTracePushCredit, run.receiver);
            queue_.pop();
            credited = true;
            pusher_profile.add(tb::kPushCredits);
        }
        pusher_profile.add_since(tb::kPushCreditCycles, t0);
        return credited;
    }

    // LEAN: credits the oldest run, which the caller has seen leave (credit_sent's loop body).
    [[gnu::hot, gnu::noinline]] void credit_oldest() {
        const Run& run = runs_[queue_.oldest];
        Rx& x = rx_[run.receiver];
        pusher_trace.log(tb::kTracePushSent, run.receiver);
        x.sent += run.units;
        noc_fast_atomic_increment<noc_mode>(
            noc_index,
            write_at_cmd_buf,
            x.sent_noc_addr,
            NOC_UNICAST_WRITE_VC,
            run.units,
            31 /*wrap*/,
            false /*linked*/,
            true /*posted*/,
            MEM_NOC_ATOMIC_RET_VAL_ADDR);
        x.inflight_units -= run.units;
        --x.runs;
        stage_counts::add_pushed(run.receiver, run.pushed - x.pushed);
        x.pushed = run.pushed;
        pusher_trace.log(tb::kTracePushCredit, run.receiver);
        queue_.pop();
        pusher_profile.add(tb::kPushCredits);
    }

    // Issues the newest run's flush-tagged last packet, if it is still held back.
    void issue_tail() {
        if (tail_.pending) {
            [[maybe_unused]] const uint32_t t0 = pusher_profile.now();
            noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/true);
            if constexpr (tensor_prefetcher::bench::kTraceIssue) {
                pusher_trace.log(tb::kTracePushStep, 0, tb::kTraceStepTagged);
            }
            write_with_trid(tail_.src, tail_.dst, tail_.len, tail_.trid);
            noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/false);
            tail_.pending = false;
            pusher_trace.log(tb::kTracePushTail);
            pusher_profile.add_since(tb::kPushTailCycles, t0);
        }
    }

    // The most blocks, up to `want`, of `entry_size` bytes that one write to receiver `x` can carry now: before the
    // end of its ring, and with the units crediting them (the gap after the end included) free.
    static FORCE_INLINE uint32_t
    ring_space(Rx& x, const LaneRing& ring, uint32_t entry_size, uint32_t units_per_block, uint32_t want) {
        const uint32_t to_end = ring.usable_bytes - x.next_offset;
        const uint32_t want_bytes = want * entry_size;
        uint32_t used = x.sent - x.acked_seen + x.inflight_units;
        // Usually all of them fit short of the ring's end in the space last seen, which settles it without reading the
        // acked count or dividing.
        if (want_bytes < to_end && used + want * units_per_block <= ring.total_units) {
            return want;
        }
        // A cached read is an L2 hit where the uncached word costs an L1 round trip, and usually current: each ack is
        // a snooped write. One that lags only shows less room, so the uncached word settles a count that looks short.
#if defined(TENSOR_PREFETCHER_BENCH_ACK_UNCACHED)
        if (true) {
#else
        x.acked_seen = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.acked_addr);
        used = x.sent - x.acked_seen + x.inflight_units;
        if (used + want * units_per_block > ring.total_units) {
#endif
            x.acked_seen = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.acked_addr + MEM_L1_UNCACHED_BASE);
            used = x.sent - x.acked_seen + x.inflight_units;
        }
        const uint32_t free_units = ring.total_units - used;
        const uint32_t free_bytes = free_units * L1_ALIGNMENT;
        uint32_t blocks = want;
        if (want_bytes > to_end || want_bytes > free_bytes) {
            blocks = (to_end < free_bytes ? to_end : free_bytes) / entry_size;
            blocks = blocks < want ? blocks : want;
        }
        // A write that reaches the ring's end is also credited the gap after it.
        if (blocks != 0 && blocks * entry_size == to_end && blocks * units_per_block + ring.gap_units > free_units) {
            --blocks;
        }
        return blocks;
    }

    // Plans receiver `x`'s next run from `stage_offset`, where its last one ended in its share, as StageCursor does: a
    // block that does not fit before the share's end starts it over. The run holds at most `blocks_left` blocks, and
    // `contiguous_blocks` (blocks lie back to back in a share only when their footprint is their size).
    static FORCE_INLINE void plan_run(
        Rx& x,
        uint32_t stage_offset,
        uint32_t share_bytes,
        uint32_t footprint,
        uint32_t contiguous_blocks,
        uint32_t blocks_left) {
        const bool wraps = stage_offset + footprint > share_bytes;
        const uint32_t at = wraps ? 0 : stage_offset;
        const uint32_t skip = wraps ? share_bytes - stage_offset : 0;
        uint32_t longest = blocks_left < x.max_run_blocks ? blocks_left : x.max_run_blocks;
        longest = longest < contiguous_blocks ? longest : contiguous_blocks;
        longest = blocks_in(share_bytes - at, footprint, longest);
        x.run_at = at;
        x.run_skip = skip;
        x.run_blocks = static_cast<uint16_t>(longest);
        x.run_need = skip + longest * footprint;
    }

    // Writes `blocks` blocks of one tensor to each receiver as the reader stages them, and returns once every one is
    // written, with its last runs possibly still in flight. False if termination was requested first.
    // Each run's fixed cost bounds what one pusher delivers, so a run touches one Rx record and issues its write and
    // credit straight to the NoC, rather than going through the generic pipe calls. And much of that cost was
    // instruction fetch: the data-movement core's L1 I$ is 4 KiB, two-way. So this loop and credit_sent are functions
    // of their own, kept together in the hot text, and what runs once per request (serve, finish, abandon, drain) is
    // cold and laid out elsewhere, rather than all of it inlined into one kernel_main several times the cache's size.
    [[gnu::hot, gnu::noinline]] bool push_tensor(
        const FifoConsumer& requests, const TensorStream& stream, uint32_t blocks) {
        const uint32_t num_receivers = stream.num_receivers;
        uint32_t blocks_sent[fifo::kMaxReceivers];
        for (uint32_t i = 0; i < num_receivers; ++i) {
            blocks_sent[i] = 0;
        }
        // Each receiver gets an equal share of the run slots, rounded up: a receiver that always has blocks staged
        // does not take them all, and no slot stays idle while a receiver could use it.
        const uint32_t max_runs_per_receiver = (kMaxRuns + num_receivers - 1) / num_receivers;
        const uint32_t entry_size = stream.block_bytes;
        const uint32_t units_per_block = entry_size / L1_ALIGNMENT;
        const uint32_t footprint = stream.block_footprint;
        const uint32_t share_bytes = stream.share_bytes;
        // Blocks lie back to back in a share, so one write moves several, only when their footprint is their size.
        const uint32_t contiguous_blocks = footprint == entry_size ? stream.share_run_blocks : 1;
        uint32_t to_write = num_receivers * blocks;
        prepare_writes();
        // Plan each receiver's first run for this tensor's blocks, from where its last run ended.
        for (uint32_t i = 0; i < num_receivers; ++i) {
            Rx& x = rx_[i];
            const uint32_t stage_offset = x.run_skip != 0 ? share_bytes - x.run_skip : x.run_at;
            plan_run(x, stage_offset, share_bytes, footprint, contiguous_blocks, blocks);
        }
        // The receiver a scan for new runs starts from, which moves on every scan.
        uint32_t first_receiver = 0;
        tensor_prefetcher::bench::refresh_mode();
        tensor_prefetcher::bench::refresh_pmc();
        tensor_prefetcher::bench::set_where(tb::kWhereTensor);
        pusher_trace.arm();
        pusher_trace.log(tb::kTracePushTensor);
        const uint32_t t_tensor = pusher_profile.now();
        [[maybe_unused]] const uint32_t i_tensor = pusher_profile.instret();
        [[maybe_unused]] const auto pmc_tensor = pusher_profile.pmc();
        WAYPOINT("TPPW");
#if defined(TENSOR_PREFETCHER_BENCH_TIGHT_WAIT)
        uint32_t unpushed_seen[fifo::kMaxReceivers] = {};
#endif
        // Passes in a row that neither credited nor wrote, and how many of them bring the write counters up to date.
        uint32_t idle_passes = 0;
        constexpr uint32_t kIdlePassesBeforeCount = 32;
        while (to_write > 0) {
            pusher_profile.add(tb::kPushLoops);
            pusher_trace.log(tb::kTracePushLoop);
            bool progressed = false;
            if constexpr (tensor_prefetcher::bench::kLeanCredit) {
                // Usually the oldest run has not left yet: ask here, and call out only to credit one that has.
                while (queue_.in_flight > (tail_.pending ? 1u : 0u) &&
                       ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, kTrids[queue_.oldest])) {
                    credit_oldest();
                    progressed = true;
                }
            } else {
                progressed = credit_sent();
            }
            if constexpr (tensor_prefetcher::bench::kTraceSteps) {
                pusher_trace.log(tb::kTracePushStep, 0, tb::kTraceStepCredited);
            }
#if defined(TENSOR_PREFETCHER_BENCH_TIGHT_WAIT)
            // The receivers this pass finds with a free run slot and too little staged (unpushed_seen: the count each
            // had).
            uint32_t unstaged = 0;
#endif
            [[maybe_unused]] const uint32_t t_scan = pusher_profile.now();
            [[maybe_unused]] uint32_t t_excluded = 0;
            // Start runs while a slot is free: to each receiver with blocks staged and room in its ring, as many of
            // its staged blocks as lie back to back in its share and fit in its ring before the ring's end, in one
            // write placed after its runs in flight.
            bool waiting_on_receiver = false;
            uint32_t i = first_receiver;
            for (uint32_t n = 0; n < num_receivers && !queue_.full(); ++n, i = i + 1 == num_receivers ? 0 : i + 1) {
                Rx& x = rx_[i];
                if (blocks_sent[i] == blocks || x.runs == max_runs_per_receiver) {
                    continue;
                }
                // Usually the reader has staged the whole planned run. Otherwise send what it has: the reader stages
                // whole runs, and a run never crosses the share's end, so every staged byte past the skipped ones is
                // another block's footprint up to the end of the share. The unpushed bytes count the runs in flight.
                uint32_t num_blocks = x.run_blocks;
                pusher_profile.add(tb::kPushStagedReloads);
#if defined(TENSOR_PREFETCHER_BENCH_TIGHT_WAIT)
                const uint32_t unpushed = stage_counts::unpushed(i);
                const uint32_t staged_bytes = x.pushed + unpushed - x.written;
#else
                const uint32_t staged_bytes = x.pushed + stage_counts::unpushed(i) - x.written;
#endif
                if constexpr (tensor_prefetcher::bench::kTraceSteps) {
                    pusher_trace.log(tb::kTracePushStep, i, tb::kTraceStepStaged);
                }
                if (staged_bytes < x.run_need) {
                    if (staged_bytes < x.run_skip + footprint) {
#if defined(TENSOR_PREFETCHER_BENCH_TIGHT_WAIT)
                        unstaged |= 1u << i;
                        unpushed_seen[i] = unpushed;
#endif
                        continue;
                    }
                    num_blocks = (staged_bytes - x.run_skip) / footprint;
                }
                const LaneRing& ring = pipes_->lane_ring(x.lane);
                const uint32_t t_space = pusher_profile.now();
                num_blocks = ring_space(x, ring, entry_size, units_per_block, num_blocks);
                if constexpr (tensor_prefetcher::bench::kProfile) {
                    const uint32_t d = pusher_profile.now() - t_space;
                    pusher_profile.add(tb::kPushSpaceCycles, d);
                    t_excluded += d;
                }
                if constexpr (tensor_prefetcher::bench::kTraceSteps) {
                    pusher_trace.log(tb::kTracePushStep, i, tb::kTraceStepSpace);
                }
                if (num_blocks == 0) {
                    waiting_on_receiver = true;
                    continue;
                }
                const uint32_t slot = queue_.next();
                const uint32_t trid = kTrids[slot];
                const uint32_t t_issue = pusher_profile.now();
                // The previous run's last packet goes out now, so its payload streamed while this run was planned.
                issue_tail();
                if constexpr (tensor_prefetcher::bench::kTraceSteps) {
                    pusher_trace.log(tb::kTracePushStep, i, tb::kTraceStepTailOut);
                }
                const uint32_t len = num_blocks * entry_size;
                const uint32_t src = stage_ring_base + i * share_bytes + x.run_at;
                const uint64_t dst = x.ring_noc_addr + x.next_offset;
                // Every whole packet but the last (the overlay cuts a transfer into NOC_OVERLAY_MAX_BYTES_IN_PACKET
                // packets from its start): the last goes later, with the flush tag.
                const uint32_t head = (len - 1) / NOC_OVERLAY_MAX_BYTES_IN_PACKET * NOC_OVERLAY_MAX_BYTES_IN_PACKET;
                if (head != 0) {
                    write_with_trid(src, dst, head, trid);
                }
                if constexpr (!tensor_prefetcher::bench::kLeanTail) {
                    // Field by field: an aggregate assignment here compiles to byte stores.
                    tail_.dst = dst + head;
                    tail_.src = src + head;
                    tail_.len = len - head;
                    tail_.trid = trid;
                    tail_.pending = true;
                }
                pusher_trace.log(tb::kTracePushHead, i, num_blocks);
                if constexpr (tensor_prefetcher::bench::kProfile) {
                    const uint32_t d = pusher_profile.now() - t_issue;
                    pusher_profile.add(tb::kPushIssueCycles, d);
                    t_excluded += d;
                    pusher_profile.add(tb::kPushRuns);
                    pusher_profile.add(tb::kPushBlocks, num_blocks);
                }
                // A write that reaches the ring's end is credited the gap after it, and the next starts at the base.
                uint32_t units = num_blocks * units_per_block;
                const uint32_t end = x.next_offset + len;
                if (end >= ring.usable_bytes) {
                    units += ring.gap_units;
                    x.next_offset = 0;
                } else {
                    x.next_offset = end;
                }
                x.inflight_units += units;
                ++x.runs;
                x.written += x.run_skip + num_blocks * footprint;
                runs_[slot] = {.receiver = i, .units = units, .pushed = x.written};
                queue_.push();
                blocks_sent[i] += num_blocks;
                plan_run(
                    x,
                    x.run_at + num_blocks * footprint,
                    share_bytes,
                    footprint,
                    contiguous_blocks,
                    blocks - blocks_sent[i]);
                to_write -= num_blocks;
                progressed = true;
                if constexpr (tensor_prefetcher::bench::kTraceSteps) {
                    pusher_trace.log(tb::kTracePushStep, i, tb::kTraceStepPlanned);
                }
#if !defined(NOC_API_V1)
                if constexpr (tensor_prefetcher::bench::kLeanTail) {
                    // The run's last packet now, with the flush tag: the booking above has let the command buffer
                    // take the head's packets, and the head's write left the id and the core in its registers.
                    noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/true);
                    if (head != 0) {
                        write_after_head(src + head, dst + head, len - head);
                    } else {
                        write_with_trid(src, dst, len, trid);
                    }
                    noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/false);
                    pusher_trace.log(tb::kTracePushTail);
                }
#endif
#if defined(TENSOR_PREFETCHER_BENCH_TAIL_EARLY)
                // The run's last packet now, not a pass later: the booking above has let the command buffer take
                // the head's packets, and the run cannot be credited, or its share staged again, until this one
                // has left too.
                issue_tail();
#endif
            }
            if constexpr (tensor_prefetcher::bench::kProfile) {
                pusher_profile.add(tb::kPushScanCycles, pusher_profile.now() - t_scan - t_excluded);
            }
            first_receiver = first_receiver + 1 == num_receivers ? 0 : first_receiver + 1;
            if (!progressed) {
                pusher_profile.add(tb::kPushIdleLoops);
                [[maybe_unused]] const uint32_t t_idle = pusher_profile.now();
                if constexpr (tensor_prefetcher::bench::kTraceSteps) {
                    pusher_trace.log(tb::kTracePushStep, 0, tb::kTraceStepIdle);
                }
                if (tail_.pending) {
                    // Nothing else to do: finish the newest run, so it can be credited.
                    issue_tail();
                    pusher_profile.add_since(tb::kPushIdleCycles, t_idle);
                    continue;
                }
                // Nothing to credit or write. The waypoint says whether writes in flight are what is left (TPPF), a
                // staged block waits for its receiver to free ring space (TPPC), or every unfinished receiver with a
                // free run slot waits for the reader to stage its next block (TPPR).
                if (queue_.in_flight != 0) {
                    pusher_profile.add(tb::kPushWaitFlightLoops);
                    WAYPOINT("TPPF");
                } else if (waiting_on_receiver) {
                    pusher_profile.add(tb::kPushWaitReceiverLoops);
                    WAYPOINT("TPPC");
                } else {
                    pusher_profile.add(tb::kPushWaitReaderLoops);
                    WAYPOINT("TPPR");
                }
#if defined(TENSOR_PREFETCHER_BENCH_TIGHT_WAIT)
                // Only two things let the next pass do more than this one did: the oldest run's writes leaving L1
                // (a credit, which also frees a run slot), and the reader staging more for a receiver found short
                // above. Wait on just those. A receiver short of ring space is waiting for an ack, which only a
                // pass's space check reads, so then the passes go on.
                if (!waiting_on_receiver && !queue_.full() && (unstaged != 0 || queue_.in_flight != 0)) {
                    pusher_trace.log(tb::kTracePushWait);
                    for (uint32_t turns = 0;; ++turns) {
                        if (queue_.in_flight != 0 &&
                            ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, kTrids[queue_.oldest])) {
                            break;
                        }
                        bool staged = false;
                        for (uint32_t waiting = unstaged; waiting != 0; waiting &= waiting - 1) {
                            const uint32_t r = __builtin_ctz(waiting);
                            if (stage_counts::unpushed(r) != unpushed_seen[r]) {
                                staged = true;
                                break;
                            }
                        }
                        if (staged) {
                            break;
                        }
                        if ((turns & 255) == 255 && requests.terminate_requested()) {
                            abandon();
                            return false;
                        }
                    }
                    pusher_profile.add_since(tb::kPushIdleCycles, t_idle);
                    continue;
                }
#endif
                ++idle_passes;
                // A wait this long may be for something another core has to do first.
                if (idle_passes == kIdlePassesBeforeCount) {
                    count_writes();
                }
                if constexpr (tensor_prefetcher::bench::kLeanIdle) {
                    // The terminate word is an uncached read, as long as the rest of an idle pass.
                    if ((idle_passes & 63) != 0) {
                        continue;
                    }
                }
                if (requests.terminate_requested()) {
                    abandon();
                    return false;
                }
                pusher_profile.add_since(tb::kPushIdleCycles, t_idle);
                continue;
            }
            idle_passes = 0;
            WAYPOINT("TPPW");
        }
        // The last run's last packet goes out now: the next tensor may be a while coming.
        issue_tail();
        count_writes();
        pusher_profile.add_since(tb::kPushTensorCycles, t_tensor);
        pusher_profile.add_since_instret(tb::kPushTensorInstret, i_tensor);
        pusher_profile.add_since_pmc(tb::kPushPmc, pmc_tensor);
        pusher_profile.publish();
        tensor_prefetcher::bench::set_where(tb::kWhereServe);
        WAYPOINT("TPPD");
        return true;
    }
    // Waits for every receiver of each pipe a DRAIN page names to ack all it was sent. False if termination
    // was requested first.
    [[gnu::cold, gnu::noinline]] static bool drain(const FifoConsumer& requests, const LanePage& page) {
        tensor_prefetcher::bench::set_where(tb::kWhereDrain);
        const uint32_t num_targets = page.header()->drain.num_targets;
        volatile tt_l1_ptr uint32_t* targets = page.body_words();
        for (uint32_t t = 0; t < num_targets; ++t) {
            const uint32_t config_page_addr = targets[t];
            volatile tt_l1_ptr uint32_t* config_page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(config_page_addr);
            // Keep the entry size the pipe last applied, so draining never re-grids it.
            PrefetcherPipe pipe(
                DramSenderConfigPage{config_page_addr},
                experimental::load_prefetcher_pipe_config_word(config_page, PREFETCHER_PIPE_CFG_APPLIED_ENTRY_SIZE));
            const uint32_t num_receivers =
                experimental::load_prefetcher_pipe_config_word(config_page, REMOTE_DFB_CFG_NUM_RECEIVERS);
            WAYPOINT("TPDW");
            for (uint32_t r = 0; r < num_receivers; ++r) {
                while (!pipe.receiver_drained(r)) {
                    if (requests.terminate_requested()) {
                        return false;
                    }
                }
            }
            WAYPOINT("TPDD");
        }
        return true;
    }

    // Each receiver's per-run state (Rx), and the receiver count and share size the stage ring's shares are laid out
    // for.
    Rx rx_[fifo::kMaxReceivers];
    uint32_t layout_receivers_ = 0;
    uint32_t layout_share_bytes_ = 0;
    // The pipes of the request being served, kept up for consecutive tensors and requests that use them with the same
    // block size.
    std::optional<LanePipes> pipes_;
    // The runs in flight, slot k's writes carrying kTrids[k].
    Run runs_[kMaxRuns] = {};
    TridQueue queue_;
    // The newest run's flush-tagged last packet, not issued yet. It goes out before the next write, so the run's
    // payload streams while the pusher credits and plans.
    HeldTail tail_;
};

// kernel_main keeps the Pusher on its stack, which shares the dispatch data-movement core's local memory
// (MEM_DISPATCH_DM_LOCAL_SIZE) with the kernel's thread-local globals, the firmware's frames and the frames of every
// call the pusher makes. At -O2 kernel_main's whole frame, the Pusher included, is about 2 KiB, and the deepest call
// under it (credit_sent) adds 144 B. A quarter of the local memory for the Pusher leaves the rest several times what
// they use.
static_assert(
    sizeof(Pusher) <= MEM_DISPATCH_DM_LOCAL_SIZE / 4,
    "The Pusher outgrows its share of the dispatch data-movement core's stack");

}  // namespace

#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
// TRACE_RING: the pusher a dump describes.
static const Pusher* dumped_pusher = nullptr;
#endif

void kernel_main() {
#if defined(TENSOR_PREFETCHER_BENCH_MICRO) && defined(ARCH_QUASAR)
    tensor_prefetcher::bench::run_pusher_micro();
#endif
    // The reader resets the stage counts as it starts.
    WAYPOINT("TPCW");
    while (!tensor_prefetcher::stage_counts::ready()) {
    }
    // On the stack: the kernel runs until fast dispatch ends, and a global would need a destructor at exit.
    Pusher pusher;
#if defined(TENSOR_PREFETCHER_BENCH_TRACE_RING)
    dumped_pusher = &pusher;
    tensor_prefetcher::bench::dump_offset = tb::kPusherDumpOffset;
    tensor_prefetcher::bench::fill_dump = [](uint32_t* state) { dumped_pusher->fill_dump(state); };
#endif
    tensor_prefetcher::serve_requests(
        [&pusher](const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
            return pusher.serve(requests, slot);
        });
    // Termination: a request may have left runs in flight for the next one.
    pusher.abandon();
}
