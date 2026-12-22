// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensor prefetcher reader. Fast dispatch runs it on a dispatch engine beside the CQ kernels, paired with
// tensor_prefetcher_pusher.cpp: the reader stages weight blocks from DRAM into this core's L1 and the
// pusher sends staged blocks on to the receivers. Its loop is tensor_prefetcher_reader.h; this file is the
// DRAM block source. As the first kernel it plans each tensor, and its own state (TENSOR_PREFETCHER_STATE_BASE)
// holds a group selector's mask. Defines: tensor_prefetcher_fifo_device.h.

#include <cstddef>
#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_fifo_device.h"
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_groups.h"
#if defined(TENSOR_PREFETCHER_BENCH_READER_V2)
// Benchmarking (tensor_prefetcher_bench.h): a reader that reads every run that fits in one pass, so the reads on both
// sides of a share's end share a pass and an id.
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_reader_v2.h"
#elif defined(TENSOR_PREFETCHER_BENCH_READER_V3)
// Benchmarking: READER_V2 with its wait as a loop of its own (one id query and one count per waiting receiver) and
// passes published between the steps of a tensor boundary.
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_reader_v3.h"
#else
#include "tt_metal/impl/buffers/kernels/tensor_prefetcher_reader.h"
#endif

namespace fifo = tt::tt_metal::tensor_prefetcher_fifo;
using tensor_prefetcher::GroupSelection;
using tensor_prefetcher::kernel_state_base;
using tensor_prefetcher::kernel_state_size;
using tensor_prefetcher::LanePage;
using tensor_prefetcher::TensorStream;
using tt::tt_metal::TensorPrefetcherEntry;
using tt::tt_metal::TensorPrefetcherTensorLayout;

static_assert(tensor_prefetcher::kPlansBlocks, "The DRAM reader reads the weights' source, so it plans what flows");

namespace {

// Reads each receiver's blocks from its slab in its lane's DRAM bank. Weights are receiver-contiguous, so
// block `b` of a group is `b` blocks past the start of that group in the receiver's slab, every block is
// ready, and a run of a group's blocks is one read. A grouped weight's slab stacks its groups, and the reader stages
// the blocks of every selected group in selection order: ascending for a mask, list order for an index list.
class DramBlockSource {
public:
    DramBlockSource() {
#if !defined(NOC_API_V1)
        // Pre-program the read command buffer's constant VC registers once; only this kernel uses read_cmd_buf.
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_REQ_VC_REG_OFFSET / 8, NOC_OVERLAY_RD_REQ_VC);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_RESP_VC_REG_OFFSET / 8, NOC_OVERLAY_RD_RESP_VC);
#endif
    }

    void begin_request(volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t num_lanes, const uint32_t* lane_receivers) {
        num_lanes_ = num_lanes;
        for (uint32_t l = 0; l < num_lanes; ++l) {
            lane_bank_[l] = slot->lane_bank_id[l];
            lane_receivers_[l] = lane_receivers[l];
        }
        cached_layout_offset_ = ~0u;
    }

    uint32_t plan_blocks(
        volatile tt_l1_ptr fifo::SlotHeader* slot,
        uint32_t e,
        const TensorStream& stream,
        uint32_t layout_offset,
        uint32_t read_trid) {
        // Every lane names the same groups and the same selector.
        const LanePage page(slot, 0);
        volatile tt_l1_ptr TensorPrefetcherEntry* entry = page.entry(e);
        // num_groups and selector_mode share a word: one uncached load (~38 cycles) reads both, where reading the
        // fields would take two, and the layout is loaded only for a selector.
        constexpr uint32_t kGroupsOffset = offsetof(TensorPrefetcherEntry, num_groups);
        constexpr uint32_t kModeShift = (offsetof(TensorPrefetcherEntry, selector_mode) - kGroupsOffset) * 8;
        static_assert(kGroupsOffset % sizeof(uint32_t) == 0 && sizeof(TensorPrefetcherEntry::num_groups) == 2);
        static_assert(kModeShift == 16 && sizeof(TensorPrefetcherEntry::selector_mode) == 1);
        const uint32_t word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(entry)[kGroupsOffset / sizeof(uint32_t)];
        const uint32_t num_groups = static_cast<uint16_t>(word);
        const uint32_t mode = static_cast<uint8_t>(word >> kModeShift);
        if (mode == tt::tt_metal::TENSOR_PREFETCHER_SELECTOR_NONE) {
            has_selector_ = false;
            return num_groups * stream.block_count;
        }
        volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_at(layout_offset);
        has_selector_ = true;
        const uint32_t selected =
            groups_.select(entry, layout->group_stride_bytes, layout->recv_stride_bytes, read_trid);
#if !defined(NOC_API_V1)
        // groups_.select() issues noc_async_read() on read_cmd_buf, which overwrites SRC_COORD.
        last_src_coord_ = ~0u;
#endif
        return selected * stream.block_count;
    }

    void begin_tensor(
        volatile tt_l1_ptr fifo::SlotHeader* slot,
        uint32_t e,
        const TensorStream& stream,
        uint32_t layout_offset,
        uint32_t /*blocks*/) {
        block_bytes_ = stream.block_bytes;
        block_count_ = stream.block_count;
        // Each lane's page holds the tensor's layout at the same offset: lane 0's gives the geometry every lane shares,
        // and each lane's own gives where its receivers' slabs lie.
        const bool layout_changed = (layout_offset != cached_layout_offset_);
        if (layout_changed) {
            volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = LanePage(slot, 0).layout_at(layout_offset);
            group_stride_ = layout->group_stride_bytes;
            block_dram_stride_ = layout->block_stride_bytes;
            if (block_dram_stride_ != block_bytes_) {
                tile_bytes_ = layout->coalesced_page_size;
                tiles_per_block_ = layout->coalesced_num_pages;
                tile_dram_stride_ = layout->sub_stride_bytes;
            } else {
                tile_bytes_ = 0;
                tiles_per_block_ = 0;
                tile_dram_stride_ = 0;
            }
        }
        uint32_t i = 0;
        for (uint32_t l = 0; l < num_lanes_; ++l) {
            const LanePage page(slot, l);
            const uint32_t base = page.entry(e)->bank_local_base;
            const uint32_t bank = lane_bank_[l];
            uint32_t recv_index_base = 0;
            uint32_t recv_stride = 0;
            if (layout_changed) {
                volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_at(layout_offset);
                recv_index_base = layout->recv_index_base;
                recv_stride = layout->recv_stride_bytes;
            }
            for (uint32_t r = 0; r < lane_receivers_[l]; ++r, ++i) {
                if (layout_changed) {
                    recv_slab_offset_[i] = (recv_index_base + r) * recv_stride;
                }
                slab_noc_base_[i] = get_noc_addr_from_bank_id<true>(bank, base + recv_slab_offset_[i]);
                selected_[i] = 0;
                group_block_[i] = 0;
            }
        }
        cached_layout_offset_ = layout_offset;
    }

#if defined(TENSOR_PREFETCHER_BENCH_READER_V2) || defined(TENSOR_PREFETCHER_BENCH_READER_V3)
    // Legacy 4-argument signatures kept only for the bench READER_V2/V3 variants.
    uint32_t plan_blocks(
        volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, const TensorStream& stream, uint32_t read_trid) {
        const LanePage page(slot, 0);
        volatile tt_l1_ptr TensorPrefetcherEntry* entry = page.entry(e);
        volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_at(entry->layout_offset);
        has_selector_ = entry->selector_mode != tt::tt_metal::TENSOR_PREFETCHER_SELECTOR_NONE;
        const uint32_t selected =
            groups_.select(entry, layout->group_stride_bytes, layout->recv_stride_bytes, read_trid);
#if !defined(NOC_API_V1)
        last_src_coord_ = ~0u;
#endif
        return selected * stream.block_count;
    }
    void begin_tensor(
        volatile tt_l1_ptr fifo::SlotHeader* slot, uint32_t e, const TensorStream& stream, uint32_t /*blocks*/) {
        block_bytes_ = stream.block_bytes;
        block_count_ = stream.block_count;
        for (uint32_t i = 0; i < stream.num_receivers; ++i) {
            const uint32_t lane = stream.lane[i];
            const LanePage page(slot, lane);
            volatile tt_l1_ptr TensorPrefetcherEntry* entry = page.entry(e);
            volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout = page.layout_at(entry->layout_offset);
            const uint32_t off = (layout->recv_index_base + stream.receiver_in_lane[i]) * layout->recv_stride_bytes;
            slab_noc_base_[i] = get_noc_addr_from_bank_id<true>(slot->lane_bank_id[lane], entry->bank_local_base + off);
            selected_[i] = 0;
            group_block_[i] = 0;
        }
        const LanePage page(slot, 0);
        volatile tt_l1_ptr TensorPrefetcherTensorLayout* layout0 = page.layout_at(page.entry(e)->layout_offset);
        group_stride_ = layout0->group_stride_bytes;
        block_dram_stride_ = layout0->block_stride_bytes;
        if (block_dram_stride_ != block_bytes_) {
            tile_bytes_ = layout0->coalesced_page_size;
            tiles_per_block_ = layout0->coalesced_num_pages;
            tile_dram_stride_ = layout0->sub_stride_bytes;
        } else {
            tile_bytes_ = 0;
            tiles_per_block_ = 0;
            tile_dram_stride_ = 0;
        }
    }
#endif
    bool ready(uint32_t /*i*/, uint32_t /*block*/) const { return true; }
    // A group's blocks are back to back in the slab, so a read runs to the end of the block's group.
    uint32_t contiguous_blocks(uint32_t i, uint32_t block, uint32_t max_blocks) const {
        ASSERT(block == selected_[i] * block_count_ + group_block_[i]);
        const uint32_t to_group_end = block_count_ - group_block_[i];
        return to_group_end < max_blocks ? to_group_end : max_blocks;
    }

    void read(uint32_t i, uint32_t block, uint32_t num_blocks, uint32_t dst) {
        ASSERT(block == selected_[i] * block_count_ + group_block_[i]);
        const uint32_t group_off =
            group_stride_ == 0 ? 0 : (has_selector_ ? groups_.group(selected_[i]) : selected_[i]) * group_stride_;
#if defined(TENSOR_PREFETCHER_BENCH_FAKE_DRAM)
        // Benchmarking (tensor_prefetcher_bench.h): the same reads with the same ids, from a worker's L1 (1) or 64 B
        // of it (2), so DRAM does not set the pace; unless the host's mode word says to read DRAM.
        if ((tensor_prefetcher::bench::mode & tt::tt_metal::tensor_prefetcher_bench::kModeRealSource) == 0) {
            issue_read(
                get_noc_addr(
                    TENSOR_PREFETCHER_BENCH_FAKE_SRC_X,
                    TENSOR_PREFETCHER_BENCH_FAKE_SRC_Y,
                    TENSOR_PREFETCHER_BENCH_FAKE_SRC_ADDR),
                dst,
                TENSOR_PREFETCHER_BENCH_FAKE_DRAM == 2 ? 64 : num_blocks * block_bytes_);
        } else
#endif
            if (block_dram_stride_ == block_bytes_) {
            const uint64_t dram_noc_addr = slab_noc_base_[i] + group_off + group_block_[i] * block_dram_stride_;
            issue_read(dram_noc_addr, dst, num_blocks * block_bytes_);
        } else {
            // Strip per-tile DRAM alignment padding (e.g. 544 B MXFP4 / 1056 B MXFP8 tiles stored at
            // 576 B / 1088 B DRAM page stride) so the stage ring and pipe carry tightly packed tiles.
            uint64_t dram_noc_addr = slab_noc_base_[i] + group_off + group_block_[i] * block_dram_stride_;
            const uint32_t total_tiles = num_blocks * tiles_per_block_;
            uint32_t dst_addr = dst;
            for (uint32_t t = 0; t < total_tiles; ++t) {
                issue_read(dram_noc_addr, dst_addr, tile_bytes_);
                dram_noc_addr += tile_dram_stride_;
                dst_addr += tile_bytes_;
            }
        }
        group_block_[i] += num_blocks;
        if (group_block_[i] == block_count_) {
            group_block_[i] = 0;
            ++selected_[i];
        }
    }

private:
    FORCE_INLINE void issue_read(uint64_t src_noc_addr, uint32_t dst, uint32_t len) {
#if defined(NOC_API_V1)
        noc_async_read(src_noc_addr, dst, len);
#else
        DEBUG_SANITIZE_NOC_READ_TRANSACTION(noc_index, src_noc_addr, dst, len);
#if defined(NOC_API_V3)
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8, src_noc_addr);
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, noc_v3_local_operand(dst));
#else
        const uint32_t coord = static_cast<uint32_t>(src_noc_addr >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
        if (coord != last_src_coord_) {
            __builtin_riscv_ttrocc_cmdbuf_wr_reg(
                read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_COORD_REG_OFFSET / 8, coord);
            last_src_coord_ = coord;
        }
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf,
            TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_SRC_ADDR_REG_OFFSET / 8,
            static_cast<uint32_t>(src_noc_addr));
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_DEST_ADDR_REG_OFFSET / 8, dst);
#endif
        __builtin_riscv_ttrocc_cmdbuf_wr_reg(
            read_cmd_buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_LEN_BYTES_REG_OFFSET / 8, len);
        __builtin_riscv_ttrocc_cmdbuf_issue_trans(read_cmd_buf);
#endif
    }

    // The reader's own state holds a group selector's mask.
    GroupSelection groups_{kernel_state_base, kernel_state_size};
    uint32_t block_bytes_ = 0;
    uint32_t block_dram_stride_ = 0;
    uint32_t tile_bytes_ = 0;
    uint32_t tiles_per_block_ = 0;
    uint32_t tile_dram_stride_ = 0;
    uint32_t block_count_ = 0;
    uint32_t group_stride_ = 0;
    uint32_t num_lanes_ = 0;
    uint32_t cached_layout_offset_ = ~0u;
    bool has_selector_ = false;
    uint32_t lane_bank_[TENSOR_PREFETCHER_LANES] = {};
    uint32_t lane_receivers_[TENSOR_PREFETCHER_LANES] = {};
    uint32_t recv_slab_offset_[fifo::kMaxReceivers] = {};
    uint64_t slab_noc_base_[fifo::kMaxReceivers] = {};
    // Where each receiver's next read starts: which of the selected groups, and which block of it. The reader reads
    // each receiver's blocks in order, so these follow it without dividing by the group's block count.
    uint32_t selected_[fifo::kMaxReceivers] = {};
    uint32_t group_block_[fifo::kMaxReceivers] = {};
#if !defined(NOC_API_V1)
    uint32_t last_src_coord_ = ~0u;
#endif
};

}  // namespace

void kernel_main() {
    DramBlockSource source;
    tensor_prefetcher::run_reader(source);
}
