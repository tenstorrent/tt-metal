// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensor prefetcher coordinator. Fast dispatch runs it on a dispatch engine beside the CQ kernels, as the only
// Tensor prefetcher kernel, when the DRAM-sender endpoints are placed on the receiver tiles
// (DramSenderPlacement::ReceiverTile). It serves the same request FIFO as the reader and pusher, but moves no data:
// for each receiver of a request it writes a PREFETCH command into the command ring of the DM that worker firmware
// keeps on that receiver's tile, and that DM reads the receiver's slab from DRAM straight into its own ring
// (hostdev/tensor_prefetcher_worker.h). Commands go out tensor by tensor and group by group across every receiver,
// so no tile's ring holds a later tensor's commands while another tile still waits for an earlier one's.
//
// Its own state (TENSOR_PREFETCHER_STATE_BASE) holds a group selector's mask and, per receiver, the slots it stages
// NoC transfers in, so a lane's receivers cost three round trips together rather than three each. Defines:
// tensor_prefetcher_fifo_device.h, and TENSOR_PREFETCHER_WORKER_REGION_BASE, the L1 address of the worker DM's region
// on every tile.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "hostdev/remote_dfb_config_layout.h"
#include "hostdev/tensor_prefetcher_worker.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_fifo_device.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_groups.h"

namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
namespace tpw = tt::tt_metal::tensor_prefetcher_worker;
using tensor_prefetcher::FifoConsumer;
using tensor_prefetcher::GroupSelection;
using tensor_prefetcher::kernel_state_base;
using tensor_prefetcher::kernel_state_size;
using tensor_prefetcher::kTrids;
using tensor_prefetcher::LanePage;
using tensor_prefetcher::region_ptr;
using tt::tt_metal::TensorPrefetcherEntry;
using tt::tt_metal::TensorPrefetcherLayoutMode;
using tt::tt_metal::TensorPrefetcherTensorLayout;

namespace {

static_assert(kTrids.size() >= 2, "The coordinator keeps its reads and its writes on ids of their own");
constexpr uint32_t kReadTrid = kTrids[0];
constexpr uint32_t kWriteTrid = kTrids[1];

// The coordinator's state, in order: the group selector's scratch, then for each receiver a pipe can have a command
// slot its command is staged in, an L1-aligned slot its command count is staged in, and two its tile's counts are read
// back into.
constexpr uint32_t kSelectorScratch = kernel_state_base;
constexpr uint32_t kSelectorScratchBytes = tt::tt_metal::kTensorPrefetcherSelectorScratchBytes;
constexpr uint32_t kCommandStage = kSelectorScratch + kSelectorScratchBytes;
constexpr uint32_t kCountStage = kCommandStage + fifo::kMaxReceivers * tpw::kCmdSlotBytes;
constexpr uint32_t kCountsReadback = kCountStage + fifo::kMaxReceivers * L1_ALIGNMENT;
static_assert(
    kCountsReadback + fifo::kMaxReceivers * 2 * L1_ALIGNMENT <= kernel_state_base + kernel_state_size,
    "tensor_prefetcher_kernels() sizes the coordinator's state for these");

// An endpoint's directory on this dispatch engine (tpw::kDirectoryTilePageWord), which a request names.
class Directory {
public:
    explicit Directory(uint32_t addr) : words_(region_ptr<uint32_t>(addr, 0)) {}

    uint32_t num_receivers() const { return words_[REMOTE_DFB_CFG_NUM_RECEIVERS]; }
    uint32_t tile_page() const { return words_[tpw::kDirectoryTilePageWord]; }
    // The worker DM region on receiver `r`'s tile.
    uint64_t tile_region(uint32_t r) const {
        volatile tt_l1_ptr uint32_t* xy = words_ + words_[PREFETCHER_PIPE_CFG_NOC_XY_OFFSET] / sizeof(uint32_t) + 2 * r;
        return get_noc_addr(xy[0], xy[1], TENSOR_PREFETCHER_WORKER_REGION_BASE);
    }

private:
    volatile tt_l1_ptr uint32_t* words_;
};

// Reads the commands written to tile `i`'s ring so far, and those its DM has finished, into its readback slots.
void issue_count_reads(uint32_t i, uint64_t tile_region) {
    const uint32_t readback = kCountsReadback + i * 2 * L1_ALIGNMENT;
    noc_async_read(tile_region + tpw::kCmdWrOffset, readback, L1_ALIGNMENT);
    noc_async_read(tile_region + tpw::kCmdRdOffset, readback + L1_ALIGNMENT, L1_ALIGNMENT);
}
uint32_t written_count(uint32_t i) { return *region_ptr<uint32_t>(kCountsReadback + i * 2 * L1_ALIGNMENT, 0); }
uint32_t finished_count(uint32_t i) {
    return *region_ptr<uint32_t>(kCountsReadback + i * 2 * L1_ALIGNMENT + L1_ALIGNMENT, 0);
}

// One command each for up to fifo::kMaxReceivers distinct tiles, sent together: the tiles' counts come back in one
// round trip, the commands land in a second and the counts that publish them in a third, however many tiles there are.
// Only this kernel writes the rings while the prefetcher runs, and it reads each tile's counts afresh per batch, so
// commands the host wrote between runs are counted.
class CommandBatch {
public:
    // Stages `command` for the tile whose worker DM region is at `tile_region`.
    void add(uint64_t tile_region, const tpw::Command& command) {
        ASSERT(size_ < fifo::kMaxReceivers);
        volatile tt_l1_ptr uint32_t* stage = region_ptr<uint32_t>(kCommandStage + size_ * tpw::kCmdSlotBytes, 0);
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&command);
        for (uint32_t w = 0; w < sizeof(command) / sizeof(uint32_t); ++w) {
            stage[w] = words[w];
        }
        tiles_[size_++] = tile_region;
    }

    // Writes each staged command into the next slot of its tile's ring once that DM has freed one, then publishes
    // them all. False if termination was requested first.
    bool send(const FifoConsumer& requests) {
        if (size_ == 0) {
            return true;
        }
        for (uint32_t i = 0; i < size_; ++i) {
            issue_count_reads(i, tiles_[i]);
        }
        noc_async_read_barrier_with_trid(kReadTrid);
        for (uint32_t i = 0; i < size_; ++i) {
            const uint32_t written = written_count(i);
            WAYPOINT("TCSW");
            // A full ring: poll that tile alone until its DM frees a slot.
            while (written - finished_count(i) >= tpw::kCmdSlots) {
                if (requests.terminate_requested()) {
                    noc_async_write_barrier_with_trid(kWriteTrid);
                    size_ = 0;
                    return false;
                }
                issue_count_reads(i, tiles_[i]);
                noc_async_read_barrier_with_trid(kReadTrid);
            }
            WAYPOINT("TCSD");
            noc_async_write_one_packet_with_trid(
                kCommandStage + i * tpw::kCmdSlotBytes,
                tiles_[i] + tpw::cmd_slot_offset(written),
                tpw::kCmdSlotBytes,
                kWriteTrid);
            *region_ptr<uint32_t>(kCountStage + i * L1_ALIGNMENT, 0) = written + 1;
        }
        // The commands land before the counts that publish them.
        noc_async_write_barrier_with_trid(kWriteTrid);
        for (uint32_t i = 0; i < size_; ++i) {
            noc_async_write_one_packet_with_trid(
                kCountStage + i * L1_ALIGNMENT, tiles_[i] + tpw::kCmdWrOffset, L1_ALIGNMENT, kWriteTrid);
        }
        // The counts land before the next batch reads them back or restages them.
        noc_async_write_barrier_with_trid(kWriteTrid);
        size_ = 0;
        return true;
    }

private:
    uint64_t tiles_[fifo::kMaxReceivers];
    uint32_t size_ = 0;
};

// Waits for a tile's DM to finish every command written to its ring. False if termination was requested first.
bool wait_for_tile(const FifoConsumer& requests, uint64_t tile_region) {
    uint32_t written = 0;
    uint32_t finished = 0;
    WAYPOINT("TCDW");
    while (true) {
        issue_count_reads(0, tile_region);
        noc_async_read_barrier_with_trid(kReadTrid);
        written = written_count(0);
        finished = finished_count(0);
        if (written == finished) {
            return true;
        }
        if (requests.terminate_requested()) {
            return false;
        }
    }
}

class Coordinator {
public:
    bool serve(const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        return LanePage(slot, 0).header()->base.cmd_id == tt::tt_metal::DRAM_PREFETCHER_CMD_DRAIN
                   ? drain(requests, slot)
                   : prefetch(requests, slot);
    }

private:
    // Every lane of a PREFETCH slot names the same tensors for its own bank's receivers.
    bool prefetch(const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        const LanePage page0(slot, 0);
        const uint32_t num_entries = page0.header()->prefetch.num_entries;
        const uint32_t num_lanes = slot->num_lanes;
        tpw::Command command;
        command.opcode = tpw::kOpPrefetch;
        for (uint32_t e = 0; e < num_entries; ++e) {
            volatile tt_l1_ptr TensorPrefetcherEntry* entry0 = page0.entry(e);
            volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout0 = page0.layout_of(entry0);
            const uint32_t num_selected =
                groups_.select(entry0, layout0->group_stride_bytes, layout0->recv_stride_bytes, kReadTrid);
            for (uint32_t k = 0; k < num_selected; ++k) {
                const uint32_t group = groups_.group(k);
                for (uint32_t l = 0; l < num_lanes; ++l) {
                    const LanePage page(slot, l);
                    volatile tt_l1_ptr TensorPrefetcherEntry* entry = page.entry(e);
                    volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_of(entry);
                    // Receiver-contiguous, batched, unpadded tiles: the host rejects the rest for this placement.
                    ASSERT(
                        layout->layout_mode == static_cast<uint32_t>(TensorPrefetcherLayoutMode::ReceiverContiguous) &&
                        layout->streaming == 0 && layout->block_stride_bytes == layout->page_bytes_per_recv);
                    const Directory directory(page.header()->prefetch.target_config_page_addr);
                    command.bank_id = slot->lane_bank_id[l];
                    command.bytes = layout->page_bytes_per_recv;
                    command.num_blocks = layout->block_count;
                    command.block_stride = layout->block_stride_bytes;
                    command.sender_page = directory.tile_page();
                    const uint32_t group_base = entry->bank_local_base + group * layout->group_stride_bytes;
                    const uint32_t recv_index_base = layout->recv_index_base;
                    const uint32_t recv_stride = layout->recv_stride_bytes;
                    const uint32_t num_receivers = directory.num_receivers();
                    // A lane's receivers are distinct tiles, so they go out as one batch.
                    for (uint32_t r = 0; r < num_receivers; ++r) {
                        command.bank_offset = group_base + (recv_index_base + r) * recv_stride;
                        batch_.add(directory.tile_region(r), command);
                    }
                    if (!batch_.send(requests)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    // Each lane of a DRAIN slot names pipes by their directories. Every receiver tile of each first finishes what
    // it was sent and then waits for its receiver's acks, so the pipe's pages may be freed once this returns.
    bool drain(const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
        tpw::Command command;
        command.opcode = tpw::kOpDrain;
        for (uint32_t pass = 0; pass < 2; ++pass) {
            for (uint32_t l = 0; l < slot->num_lanes; ++l) {
                const LanePage page(slot, l);
                const uint32_t num_targets = page.header()->drain.num_targets;
                for (uint32_t t = 0; t < num_targets; ++t) {
                    const Directory directory(page.body_words()[t]);
                    command.sender_page = directory.tile_page();
                    for (uint32_t r = 0; r < directory.num_receivers(); ++r) {
                        if (pass == 0) {
                            batch_.add(directory.tile_region(r), command);
                        } else if (!wait_for_tile(requests, directory.tile_region(r))) {
                            return false;
                        }
                    }
                    if (!batch_.send(requests)) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    GroupSelection groups_{kSelectorScratch, kSelectorScratchBytes};
    CommandBatch batch_;
};

}  // namespace

void kernel_main() {
    Coordinator coordinator;
    tensor_prefetcher::serve_requests(
        [&coordinator](const FifoConsumer& requests, volatile tt_l1_ptr fifo::SlotHeader* slot) {
            return coordinator.serve(requests, slot);
        });
}
