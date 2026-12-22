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
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_fifo_device.h"

namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
using experimental::DramSenderConfigPage;
using experimental::PrefetcherPipe;
using tensor_prefetcher::blocks_in;
using tensor_prefetcher::FifoConsumer;
using tensor_prefetcher::kTrids;
using tensor_prefetcher::LanePage;
using tensor_prefetcher::region;
using tensor_prefetcher::stage_ring_base;
using tensor_prefetcher::stage_ring_size;
namespace stage_counts = tensor_prefetcher::stage_counts;
using tensor_prefetcher::TensorStream;
using tensor_prefetcher::TridQueue;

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
    // Stage bytes currently in flight (written, not yet credited) for this receiver.
    uint32_t inflight_stage_bytes = 0;
    // Blocks remaining to write in the current tensor for this receiver.
    uint32_t blocks_left = 0;
    // The next run, planned when the last one was written (plan_run): where in the share it starts (as StageCursor
    // places it), the bytes before the share's end it skips to start there, the staged bytes past written runs it
    // needs to carry all of its blocks, and that block count.
    uint32_t run_at = 0;
    uint32_t run_skip = 0;
    uint32_t run_need = 0;
    uint16_t run_blocks = 0;
    // Most blocks one run carries from pipe half-ring / transfer cap, and further clamped by contiguous blocks in the
    // stage share for the pipe's entry_size (1 when a block's footprint exceeds its size).
    uint16_t max_run_blocks = 0;
    uint16_t tensor_max_run = 0;
    uint8_t lane = 0;
    uint8_t runs = 0;
};
static_assert(sizeof(Rx) == 64, "A receiver's per-run state is one cache line");

constexpr uint32_t kMaxRuns = TridQueue::kSlots;

// A run in flight: written to its receiver and not credited yet. Padded to 16 B so slot indexing is a single shift.
struct alignas(16) Run {
    uint32_t receiver = 0;
    // Units credited in the receiver's ring, and stage-share bytes freed for the reader once the write leaves L1.
    uint32_t units = 0;
    uint32_t stage_bytes = 0;
};
static_assert(sizeof(Run) == 16);

// The PrefetcherPipe of each lane, alive for a run of tensors with the same block size. Constructing one applies
// that block size to the pipe; destroying it persists the pipe's cursors for the next request. While it is alive the
// pusher writes and credits the receivers itself, through the Rx records it fills in (PrefetcherPipe::receiver_ring).
class LanePipes {
public:
    LanePipes(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes, uint32_t entry_size, Rx* rx) :
        rx_(rx), entry_size_(entry_size), footprint_(fifo::stage_block_footprint(entry_size)), num_lanes_(num_lanes) {
        // One thread owns every receiver: the Rx records are not partitioned between threads.
        ASSERT(get_num_threads() == 1);
        const uint32_t transfer_blocks = TensorStream::max_run_blocks(entry_size);
        const uint32_t contiguous_blocks = footprint_ == entry_size ? transfer_blocks : 1;
        uint32_t i = 0;
        for (uint32_t l = 0; l < num_lanes_; ++l) {
            const uint32_t config_page_addr = LanePage(slot, l).header()->prefetch.target_config_page_addr;
            config_page_addr_[l] = config_page_addr;
            new (&storage_[l]) PrefetcherPipe(DramSenderConfigPage{config_page_addr}, entry_size);
            PrefetcherPipe& pipe = (*this)[l];
            const uint32_t ring_entries = pipe.ring_entries();
            const uint32_t half_ring = ring_entries < 2 ? 1 : ring_entries / 2;
            const uint32_t max_run = half_ring < transfer_blocks ? half_ring : transfer_blocks;
            const uint32_t tensor_max_run = max_run < contiguous_blocks ? max_run : contiguous_blocks;
            // The lanes' receivers in lane order, as TensorStream numbers them.
            const uint32_t num_receivers = pipe.num_receivers();
            for (uint32_t r = 0; r < num_receivers; ++r, ++i) {
                ASSERT(i < fifo::kMaxReceivers);
                const PrefetcherPipe::ReceiverRing ring = pipe.receiver_ring(r, Noc{});
                // issue_credit() pre-programs NOC_AT_IND_32(0), which requires 16 B-aligned credit targets.
                ASSERT(((ring.sent_noc_addr >> 2) & 0x3) == 0);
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
                x.tensor_max_run = static_cast<uint16_t>(tensor_max_run);
                x.lane = static_cast<uint8_t>(l);
                x.runs = 0;
            }
        }
        num_receivers_ = i;
        max_runs_per_receiver_ = (kMaxRuns + i - 1) / i;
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
    uint32_t footprint() const { return footprint_; }
    uint32_t num_receivers() const { return num_receivers_; }
    uint32_t max_runs_per_receiver() const { return max_runs_per_receiver_; }

    // Whether PREFETCH slot `slot` goes through these pipes: the same pipe for each of its lanes.
    FORCE_INLINE bool carries(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes) const {
        if (num_lanes != num_lanes_) {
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
    uint32_t footprint_ = 0;
    uint32_t num_lanes_ = 0;
    uint32_t num_receivers_ = 0;
    uint32_t max_runs_per_receiver_ = 1;
};

// Packets the pusher has written and not yet added to the NoC write counters (count_writes).
// The NoC counters live in firmware data shared across this engine's data-movement cores, in a cache line with the
// reader's read counter and bank offsets. Counting in a local word avoids bouncing that line between reader and pusher
// on every run.
uint32_t uncounted_write_packets = 0;

// Brings the NoC write counters up to date, both together as for any write that carries a transaction id. The
// barriers the pusher's writes are waited on with ask the RoCC what is outstanding and do not read the counters, but
// they stay the NoC API's totals of writes issued, so the pusher calls this wherever it stops writing: at finish, at
// termination, and when it has waited a while. (With NOC_API_V1 each write counts itself.)
FORCE_INLINE void count_writes() {
    if (uncounted_write_packets != 0) {
        noc_nonposted_writes_num_issued[noc_index] += uncounted_write_packets;
        noc_nonposted_writes_acked[noc_index] += uncounted_write_packets;
        uncounted_write_packets = 0;
    }
}

// Sets the constant registers on write_cmd_buf (unicast non-posted writes) and scmdbuf (posted unicast credit
// atomics). Called whenever LanePipes is constructed, since PrefetcherPipe construction may use scmdbuf on resize;
// while LanePipes stays open, nothing else on this core writes either buffer.
FORCE_INLINE void prepare_writes() {
#if !defined(NOC_API_V1)
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MISC_REG_OFFSET / 8, CMD_BUF_MISC_WRITE_TRANS);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8, NOC_UNICAST_WRITE_VC);
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(
        write_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_WR_RESP_VC);
    constexpr uint64_t kCreditMisc = CMD_BUF_MISC_ATOMIC_TRANS | CMD_BUF_MISC_SRC_INCLUDE | CMD_BUF_MISC_POSTED;
    constexpr uint64_t kCreditAtLen =
        NOC_AT_INS(NOC_AT_INS_INCR_GET) | NOC_AT_WRAP(31) | NOC_AT_IND_32(0) | NOC_AT_IND_32_SRC(0);
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_MISC_REG_OFFSET / 8, kCreditMisc);
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8, NOC_UNICAST_WRITE_VC);
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_WR_RESP_VC);
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8, kCreditAtLen);
#endif
}

// Posted unicast atomic increment crediting `units` to a receiver's 16 B-aligned `sent_noc_addr`, reusing the
// constant scmdbuf registers set by prepare_writes().
FORCE_INLINE void issue_credit(uint64_t sent_noc_addr, uint32_t units) {
#if defined(NOC_API_V1)
    noc_fast_atomic_increment<noc_mode>(
        noc_index,
        write_at_cmd_buf,
        sent_noc_addr,
        NOC_UNICAST_WRITE_VC,
        units,
        31 /*wrap*/,
        false /*linked*/,
        true /*posted*/,
        MEM_NOC_ATOMIC_RET_VAL_ADDR);
#elif defined(NOC_API_V3)
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, sent_noc_addr);
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_INLINE_DATA_REG_OFFSET / 8, static_cast<uint64_t>(units));
    __builtin_riscv_ttrocc_scmdbuf_issue_trans();
#else
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, static_cast<uint32_t>(sent_noc_addr));
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_COORD_REG_OFFSET / 8,
        static_cast<uint32_t>(sent_noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK);
    __builtin_riscv_ttrocc_scmdbuf_wr_reg(
        TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_INLINE_DATA_REG_OFFSET / 8, static_cast<uint64_t>(units));
    __builtin_riscv_ttrocc_scmdbuf_issue_trans();
#endif
}

// A NoC write of `len` bytes from this core's L1 to `dst`, tagged `trid`, on the write command buffer and
// NOC_UNICAST_WRITE_VC: what Noc::async_write<NocOptions::TXN_ID> issues, less the registers prepare_writes set.
FORCE_INLINE void write_with_trid(uint32_t src, uint64_t dst, uint32_t len, uint32_t trid) {
    DEBUG_SANITIZE_NOC_TXN_ID(noc_index, trid);
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc_index, dst, src, len);
#if defined(NOC_API_V1)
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
    __builtin_riscv_ttrocc_cmdbuf_issue_trans(write_cmd_buf);
#endif
}

// The `len` bytes that follow what the last write_with_trid moved, to the same core with the same id. Only the source,
// the address in that core and the length differ, and the command buffer keeps its other registers from that write.
FORCE_INLINE void write_rest_of_run(uint32_t src, uint64_t dst, uint32_t len, [[maybe_unused]] uint32_t trid) {
#if defined(NOC_API_V1)
    write_with_trid(src, dst, len, trid);
#else
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(noc_index, dst, src, len);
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
#endif
}

// The pusher, which lives as long as the kernel does. Its runs stay in flight from one tensor to the next, and from
// one request to the next when that request is already queued through the same pipes, so a tensor's last runs leave
// while the next tensor's first ones go out; it waits for them all (finish) only before anything that needs the
// pipes idle or rebuilt.
class Pusher {
public:
    // Serves one request slot. False if termination was requested first.
    [[gnu::hot]] bool serve(const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        const uint32_t num_lanes = slot->num_lanes;
        ASSERT(num_lanes > 0);
        volatile tt_l1_ptr tt::tt_metal::TensorPrefetcherRequestHeader* header = LanePage(slot, 0).header();
        if (header->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_DRAIN) {
            return serve_drain(requests, slot, num_lanes);
        }
        ASSERT(header->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH);
        return push_request(requests, slot, num_lanes, header->prefetch.num_entries);
    }

    // Waits for every run in flight to leave L1 and credits it, then closes the pipes. False if termination was
    // requested first (abandon() has waited for the writes to leave L1, without crediting them).
    [[gnu::cold, gnu::noinline]] bool finish(const FifoConsumer& requests) {
        WAYPOINT("TPFW");
        while (queue_.in_flight > 0) {
            if (!credit_sent() && requests.terminate_requested()) {
                abandon();
                return false;
            }
        }
        count_writes();
        WAYPOINT("TPFD");
        pipes_.reset();
        return true;
    }

    // Termination: waits for every write in flight to leave L1 (without crediting them) and closes the pipes.
    [[gnu::cold, gnu::noinline]] void abandon() {
        count_writes();
        for (uint32_t k = 0; k < kMaxRuns; ++k) {
            noc_async_write_flushed_with_trid(kTrids[k]);
        }
        queue_.in_flight = 0;
        pipes_.reset();
    }

private:
    [[gnu::cold, gnu::noinline]] bool serve_drain(
        const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes) {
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

    [[gnu::cold, gnu::noinline]] bool reset_layout(
        const FifoConsumer& requests, uint32_t num_receivers, uint32_t share_bytes) {
        // The reader lays the stage ring out for new shares only once it is empty, and starts each share over.
        if (!finish(requests)) {
            return false;
        }
        layout_receivers_ = num_receivers;
        layout_share_bytes_ = share_bytes;
        for (uint32_t i = 0; i < fifo::kMaxReceivers; ++i) {
            rx_[i].run_at = 0;
            rx_[i].run_skip = 0;
        }
        return true;
    }

    [[gnu::cold, gnu::noinline]] bool open_pipes(
        const FifoConsumer& requests,
        volatile tt_l1_ptr fifo::SlotHeader* slot,
        uint32_t num_lanes,
        uint32_t block_bytes) {
        if (!finish(requests)) {
            return false;
        }
        pipes_.emplace(slot, num_lanes, block_bytes, rx_);
        prepare_writes();
        return true;
    }

    [[gnu::cold, gnu::noinline]] static uint32_t count_slot_receivers(
        volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes) {
        uint32_t total = 0;
        for (uint32_t l = 0; l < num_lanes; ++l) {
            const uint32_t cfg = LanePage(slot, l).header()->prefetch.target_config_page_addr;
            total += experimental::load_prefetcher_pipe_config_word(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cfg), REMOTE_DFB_CFG_NUM_RECEIVERS);
        }
        ASSERT(total > 0 && total <= fifo::kMaxReceivers);
        return total;
    }

    // Credits every run whose writes have left this core's L1, oldest first, and returns whether any did.
    [[gnu::hot, gnu::noinline]] bool credit_sent() {
        bool credited = false;
        while (queue_.in_flight > 0 &&
               ncrisc_noc_nonposted_write_with_transaction_id_sent(noc_index, kTrids[queue_.oldest])) {
            const Run& run = runs_[queue_.oldest];
            const uint32_t receiver = run.receiver;
            const uint32_t units = run.units;
            const uint32_t stage_bytes = run.stage_bytes;
            Rx& x = rx_[receiver];
            // Data has left this core's L1: free the stage share before issuing the credit atomic so the reader wakes
            // sooner and add_pushed does not stall behind scmdbuf_issue_trans.
            stage_counts::add_pushed(receiver, stage_bytes);
            issue_credit(x.sent_noc_addr, units);
            // Non-RoCC updates overlap with scmdbuf draining the atomic into the NIU.
            x.sent += units;
            x.inflight_units -= units;
            x.inflight_stage_bytes -= stage_bytes;
            --x.runs;
            queue_.pop();
            credited = true;
        }
        return credited;
    }

    // The most blocks, up to `want`, of `entry_size` bytes that one write to receiver `x` can carry now: before the
    // end of its ring, and with the units crediting them (the gap after the end included) free. Returns the matching
    // payload byte length in `len_bytes`.
    static FORCE_INLINE uint32_t
    ring_space(Rx& x, const LaneRing& ring, uint32_t entry_size, uint32_t want, uint32_t& len_bytes) {
        const uint32_t to_end = ring.usable_bytes - x.next_offset;
        uint32_t want_bytes = want * entry_size;
        if (want_bytes > to_end) {
            want = to_end / entry_size;
            if (want == 0) {
                len_bytes = 0;
                return 0;
            }
            want_bytes = want * entry_size;
        }
        uint32_t need_units = want_bytes / L1_ALIGNMENT;
        if (want_bytes == to_end) {
            // A write that reaches the ring's end is also credited the gap after it.
            need_units += ring.gap_units;
        }
        const uint32_t sent_plus_inflight = x.sent + x.inflight_units;
        if (sent_plus_inflight - x.acked_seen + need_units <= ring.total_units) {
            len_bytes = want_bytes;
            return want;
        }
        // A cached read is an L2 hit where the uncached word costs an L1 round trip, and usually current: each ack is
        // a snooped write. One that lags only shows less room, so the uncached word settles a count that looks short.
        x.acked_seen = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.acked_addr);
        if (sent_plus_inflight - x.acked_seen + need_units <= ring.total_units) {
            len_bytes = want_bytes;
            return want;
        }
        x.acked_seen = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(x.acked_addr + MEM_L1_UNCACHED_BASE);
        const uint32_t used = sent_plus_inflight - x.acked_seen;
        if (used + need_units <= ring.total_units) {
            len_bytes = want_bytes;
            return want;
        }
        const uint32_t free_units = ring.total_units - used;
        const uint32_t free_bytes = free_units * L1_ALIGNMENT;
        uint32_t blocks = free_bytes / entry_size;
        if (blocks >= want) {
            blocks = want - 1;
        }
        len_bytes = blocks * entry_size;
        return blocks;
    }

    // Plans receiver `x`'s next run from `stage_offset`, where its last one ended in its share, as StageCursor does: a
    // block that does not fit before the share's end starts it over.
    static FORCE_INLINE void plan_run(
        Rx& x, uint32_t stage_offset, uint32_t share_bytes, uint32_t footprint, uint32_t blocks_left) {
        const bool wraps = stage_offset + footprint > share_bytes;
        const uint32_t at = wraps ? 0 : stage_offset;
        const uint32_t skip = wraps ? share_bytes - stage_offset : 0;
        uint32_t longest = blocks_left < x.tensor_max_run ? blocks_left : x.tensor_max_run;
        longest = blocks_in(share_bytes - at, footprint, longest);
        x.run_at = at;
        x.run_skip = skip;
        x.run_blocks = static_cast<uint16_t>(longest);
        x.run_need = skip + longest * footprint;
    }

    // Serves every tensor of a PREFETCH slot, keeping runs in flight across tensors and into a queued PREFETCH slot
    // that targets the same pipes. Kept hot together with credit_sent() so the inner loop and tensor boundaries stay
    // in the 4 KiB I$.
    [[gnu::hot, gnu::noinline]] bool push_request(
        const FifoConsumer& requests,
        volatile tt_l1_ptr fifo::SlotHeader* slot,
        uint32_t num_lanes,
        uint32_t num_tensors) {
        if (pipes_ && !pipes_->carries(slot, num_lanes) && !finish(requests)) {
            return false;
        }
        if (num_tensors != 0) {
            const uint32_t num_receivers = pipes_ ? pipes_->num_receivers() : count_slot_receivers(slot, num_lanes);
            if (num_receivers != layout_receivers_) {
                const uint32_t share_bytes = fifo::stage_share_bytes(stage_ring_size, num_receivers);
                if (!reset_layout(requests, num_receivers, share_bytes)) {
                    return false;
                }
            }
            const uint32_t share_bytes = layout_share_bytes_;
            const LanePage page0(slot, 0);
            uint32_t cached_layout_offset = ~0u;
            uint32_t block_bytes = 0;

            for (uint32_t e = 0; e < num_tensors; ++e) {
                // Free completed runs from the previous tensor/slot before stalling on uncached slot loads.
                if (queue_.in_flight > 0) {
                    credit_sent();
                }
                const uint32_t layout_offset = page0.entry(e)->layout_offset;
                if (layout_offset != cached_layout_offset) {
                    volatile tt_l1_ptr tt::tt_metal::TensorPrefetcherTensorLayout* layout =
                        reinterpret_cast<volatile tt_l1_ptr tt::tt_metal::TensorPrefetcherTensorLayout*>(
                            reinterpret_cast<volatile tt_l1_ptr uint8_t*>(page0.header()) + layout_offset);
                    ASSERT(
                        layout->layout_mode ==
                            static_cast<uint32_t>(tt::tt_metal::TensorPrefetcherLayoutMode::ReceiverContiguous) &&
                        layout->streaming == 0);
                    block_bytes = layout->page_bytes_per_recv;
                    ASSERT(block_bytes <= fifo::max_stage_block_bytes(share_bytes));
                    cached_layout_offset = layout_offset;
                }
                uint32_t blocks = 0;
                if (!tensor_prefetcher::wait_for_tensor_blocks(
                        requests, slot, e, blocks, [&] { return credit_sent(); })) {
                    abandon();
                    return false;
                }
                if (blocks == 0) {
                    continue;
                }
                if (!pipes_ || pipes_->entry_size() != block_bytes) {
                    if (!open_pipes(requests, slot, num_lanes, block_bytes)) {
                        return false;
                    }
                }

                const uint32_t entry_size = pipes_->entry_size();
                const uint32_t footprint = pipes_->footprint();
                const uint32_t max_runs_per_receiver = pipes_->max_runs_per_receiver();
                uint32_t to_write = num_receivers * blocks;
                for (uint32_t i = 0; i < num_receivers; ++i) {
                    Rx& x = rx_[i];
                    x.blocks_left = blocks;
                    const uint32_t stage_offset = x.run_skip != 0 ? share_bytes - x.run_skip : x.run_at;
                    plan_run(x, stage_offset, share_bytes, footprint, blocks);
                }

                uint32_t first_receiver = 0;
                uint32_t idle_passes = 0;
                // Polling the uncached terminate word costs an L1 round trip (~38 cycles), and flushing the shared
                // write counters bounces a cache line with the reader. Checking every 32 idle passes keeps shutdown
                // reaction under ~1 us while keeping the active poll loop free of uncached stalls.
                constexpr uint32_t kIdlePollPeriod = 32;
#if !defined(NOC_API_V1)
                uint32_t local_write_packets = 0;
#endif
                WAYPOINT("TPPW");
                while (to_write > 0) {
                    bool progressed = queue_.in_flight != 0 && credit_sent();
                    bool waiting_on_receiver = false;
                    uint32_t i = first_receiver;
                    for (uint32_t n = 0; n < num_receivers && !queue_.full();
                         ++n, i = i + 1 == num_receivers ? 0 : i + 1) {
                        Rx& x = rx_[i];
                        const uint32_t left = x.blocks_left;
                        if (left == 0 || x.runs == max_runs_per_receiver) {
                            continue;
                        }
                        uint32_t num_blocks = x.run_blocks;
                        const uint32_t staged_bytes = stage_counts::unpushed(i) - x.inflight_stage_bytes;
                        if (staged_bytes < x.run_need) {
                            if (staged_bytes < x.run_skip + footprint) {
                                continue;
                            }
                            num_blocks = (staged_bytes - x.run_skip) / footprint;
                        }
                        const LaneRing& ring = pipes_->lane_ring(x.lane);
                        uint32_t len = 0;
                        num_blocks = ring_space(x, ring, entry_size, num_blocks, len);
                        if (num_blocks == 0) {
                            waiting_on_receiver = true;
                            continue;
                        }
                        const uint32_t slot_idx = queue_.next();
                        const uint32_t trid = kTrids[slot_idx];
                        const uint32_t src = stage_ring_base + i * share_bytes + x.run_at;
                        const uint64_t dst = x.ring_noc_addr + x.next_offset;
                        // Split off the final packet so it can carry the flush tag (ordering data before credit).
                        // Issuing the head before booking the run overlaps non-RoCC bookkeeping with the command
                        // buffer's busy window (~5 cycles/packet).
                        const uint32_t head_pkts = (len - 1) / NOC_OVERLAY_MAX_BYTES_IN_PACKET;
                        const uint32_t head = head_pkts * NOC_OVERLAY_MAX_BYTES_IN_PACKET;
#if !defined(NOC_API_V1)
                        local_write_packets += head_pkts + 1;
#endif
                        if (head != 0) {
                            write_with_trid(src, dst, head, trid);
                        }
                        uint32_t units = len / L1_ALIGNMENT;
                        const uint32_t end = x.next_offset + len;
                        if (end >= ring.usable_bytes) {
                            units += ring.gap_units;
                            x.next_offset = 0;
                        } else {
                            x.next_offset = end;
                        }
                        const uint32_t run_stage_bytes =
                            num_blocks == x.run_blocks
                                ? x.run_need
                                : x.run_skip + (footprint == entry_size ? len : num_blocks * footprint);
                        const uint32_t next_stage_offset = x.run_at + (run_stage_bytes - x.run_skip);
                        x.inflight_units += units;
                        x.inflight_stage_bytes += run_stage_bytes;
                        ++x.runs;
                        runs_[slot_idx] = {.receiver = i, .units = units, .stage_bytes = run_stage_bytes};
                        queue_.push();
                        const uint32_t new_left = left - num_blocks;
                        x.blocks_left = new_left;
                        plan_run(x, next_stage_offset, share_bytes, footprint, new_left);
                        to_write -= num_blocks;
                        progressed = true;
                        noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/true);
                        if (head != 0) {
                            write_rest_of_run(src + head, dst + head, len - head, trid);
                        } else {
                            write_with_trid(src, dst, len, trid);
                        }
                        noc_set_packet_tags<write_cmd_buf>(/*snoop=*/false, /*flush=*/false);
                    }
                    first_receiver = first_receiver + 1 == num_receivers ? 0 : first_receiver + 1;
                    if (!progressed) {
                        if (queue_.in_flight != 0) {
                            WAYPOINT("TPPF");
                        } else if (waiting_on_receiver) {
                            WAYPOINT("TPPC");
                        } else {
                            WAYPOINT("TPPR");
                        }
                        if ((++idle_passes & (kIdlePollPeriod - 1)) == 0) {
#if !defined(NOC_API_V1)
                            uncounted_write_packets += local_write_packets;
                            local_write_packets = 0;
#endif
                            count_writes();
                            if (requests.terminate_requested()) {
                                abandon();
                                return false;
                            }
                        }
                        continue;
                    }
                    idle_passes = 0;
                    WAYPOINT("TPPW");
                }
#if !defined(NOC_API_V1)
                uncounted_write_packets += local_write_packets;
#endif
                WAYPOINT("TPPD");
            }
        }
        // Keep runs in flight into a queued PREFETCH slot that targets the same pipes; otherwise finish now.
        volatile tt_l1_ptr fifo::SlotHeader* next = requests.next_slot();
        const bool next_continues =
            next != nullptr && next->command == fifo::kSlotRequest && pipes_ &&
            pipes_->carries(next, next->num_lanes) &&
            LanePage(next, 0).header()->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_PREFETCH;
        return next_continues || finish(requests);
    }

    // Waits until every receiver of every pipe named by a DRAIN lane page has acknowledged every block sent to it.
    [[gnu::cold, gnu::noinline]] static bool drain(const FifoConsumer& requests, const LanePage& page) {
        const uint32_t num_targets = page.header()->drain.num_targets;
        volatile tt_l1_ptr uint32_t* targets = page.body_words();
        for (uint32_t t = 0; t < num_targets; ++t) {
            const uint32_t config_page_addr = targets[t];
            volatile tt_l1_ptr uint32_t* config_page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(config_page_addr);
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

    Rx rx_[fifo::kMaxReceivers];
    uint32_t layout_receivers_ = 0;
    uint32_t layout_share_bytes_ = 0;
    std::optional<LanePipes> pipes_;
    Run runs_[kMaxRuns] = {};
    TridQueue queue_;
};

static_assert(
    sizeof(Pusher) <= MEM_DISPATCH_DM_LOCAL_SIZE / 4,
    "The Pusher outgrows its share of the dispatch data-movement core's stack");

}  // namespace

void kernel_main() {
    WAYPOINT("TPCW");
    while (!tensor_prefetcher::stage_counts::ready()) {
    }
    Pusher pusher;
    tensor_prefetcher::serve_requests(
        [&pusher](const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
            return pusher.serve(requests, slot);
        });
    // Termination: a request may have left runs in flight for the next one.
    pusher.abandon();
}
