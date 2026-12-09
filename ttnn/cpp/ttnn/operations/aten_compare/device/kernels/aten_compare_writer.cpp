// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_compare writer (BRISC, NoC1) — block operation `store_block` (tile_stream), `scatter_row0_block` and
// `store_block` (row1_gather).
//
// Output page ids follow the walk (aten_compare_walk.hpp), stepped with counters. Per block: one wait for the block's
// result pages, every page write issued back to back, one noc_async_writes_flushed (the L1 source may be recycled),
// one pop. One write barrier per kernel. The ragged block is always this core's last (matches the reader and compute
// quanta). A padded output's tile padding arrives already zero: the compute's packer masks it while packing each edge
// tile (Perf 2, writer_zero_pad: the writer's same-core NoC zero copies were ~1.2 us serial on the critical path of a
// short padded cell — (3,50,200) ne (3,50,1) 3090 -> 2561 ns once moved into the packer).
//
// row1_gather (gather_tiles != 0): each cb_out_tiles page is a working tile whose row j is row 0 of the j-th output
// tile of the working tile (aten_compare_walk.hpp walk_working_tile — the same segmentation as the reader and compute).
// cb_out_staging is a writer-private ring of staging_tiles whole output pages, zeroed once before the first wait; only
// their row 0 is ever rewritten, so rows 1-31 (the output's padding) stay zero for the whole kernel.
// scatter_row0_block copies result row j into row 0 of the next staging page — two same-offset-mod-16 local copies
// (faces 0 and 1), the right-edge tile's columns >= out_W copied from the page's own zero row 1 — and store_block
// writes whole staging pages. Pages go out in batches of staging_batch: one read barrier for the batch's copies, then
// its writes, tagged with the batch's own write transaction id. A batch's pages are refilled one ring turn later, after
// a flushed-with-id wait on that batch's earlier writes (they have left L1), while the other batches stay in flight.
// A working tile's page is popped once its rows are copied (its last batch's read barrier).
//
// Split writes (row1_gather, noc0_share_num != 0): every page (noc0_share_num out of noc0_share_den, spread evenly)
// goes out on the *other* NoC (the reader's, NoC0) instead of this kernel's NoC1. Measured on Blackhole: a full-grid
// write stream to interleaved DRAM is NoC-route bound, not DRAM bound — 9.27 MiB of 2 KiB pages take ~35 us on NoC1 and
// ~59 us on NoC0 — and the two NoCs' routes add up. The program then runs both data-movement kernels in DM_DYNAMIC_NOC
// mode (per-RISC command buffers and barrier counters on both NoCs). Writes on the other NoC carry ids from the top of
// the id range down, disjoint from the reader's read ids (from 1 up), since a per-id counter counts both RISCs'
// requests on a NoC.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_compare/device/kernels/aten_compare_args.hpp"

namespace {

using aten_compare::TILE_DIM;
using aten_compare::WALK_DIMS;

// The output tile: BFLOAT16, four 16x16 faces, face-row-major.
constexpr uint32_t OUT_ELEM_BYTES = 2;
constexpr uint32_t FACE_DIM = 16;
constexpr uint32_t OUT_ROW_BYTES = FACE_DIM * OUT_ELEM_BYTES;
constexpr uint32_t OUT_FACE_BYTES = FACE_DIM * OUT_ROW_BYTES;

// scatter_row0_block, one output tile: result row j (`src` = its faces-0/2 piece; faces 1/3 one face further) -> row 0
// of staging page `dst`; columns >= valid_cols come from the staging page's own row 1, which is always zero.
// Every source / destination pair is at equal offsets mod 16 (face rows are 32 B apart); no copies overlap.
inline void scatter_row0(uint32_t src, uint32_t dst, uint32_t valid_cols) {
#if !defined(ATEN_COMPARE_ABLATE_DM) && !defined(ATEN_COMPARE_ABLATE_SCATTER)
    if (valid_cols >= 2 * FACE_DIM) {
        noc_async_read_with_state(src, dst, OUT_ROW_BYTES);
        noc_async_read_with_state(src + OUT_FACE_BYTES, dst + OUT_FACE_BYTES, OUT_ROW_BYTES);
        return;
    }
    const uint32_t left = valid_cols < FACE_DIM ? valid_cols : FACE_DIM;  // valid columns of face 0
    const uint32_t right = valid_cols - left;                             // of face 1
    for (uint32_t f = 0; f < 2; ++f) {
        const uint32_t cols = f == 0 ? left : right;
        const uint32_t face = f * OUT_FACE_BYTES;
        if (cols != 0) {
            noc_async_read_with_state(src + face, dst + face, cols * OUT_ELEM_BYTES);
        }
        const uint32_t tail = cols * OUT_ELEM_BYTES;
        if (tail < OUT_ROW_BYTES) {
            noc_async_read_with_state(dst + face + OUT_ROW_BYTES + tail, dst + face + tail, OUT_ROW_BYTES - tail);
        }
    }
#endif
}

// Split writes: spreads `num` of every `den` pages evenly onto the other NoC (num == 0: none).
template <uint32_t num, uint32_t den>
struct WriteNocs {
    uint32_t acc = 0;
    FORCE_INLINE bool next_on_other() {
        if constexpr (num == 0) {
            return false;
        } else {
            acc += num;
            if (acc < den) {
                return false;
            }
            acc -= den;
            return true;
        }
    }
};

}  // namespace

void kernel_main() {
    namespace ct = aten_compare::writer_ct;
    namespace rt = aten_compare::writer_rt;
    namespace common_slot = aten_compare::writer_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t ht_level = get_compile_time_arg_val(ct::HT_LEVEL);  // walk level of the tile-row axis
    constexpr uint32_t wt_level = ht_level == WALK_DIMS - 1 ? WALK_DIMS - 2 : WALK_DIMS - 1;
    // walk_linear: output page ids are the walk index (row-major, tile-aligned): a counter, no walk args read.
    constexpr bool walk_linear = get_compile_time_arg_val(ct::LINEAR) != 0;
    // row1_gather: output tiles per working tile (0: tile_stream), face-tile rows per working-tile row, whether a
    // working tile ends at each output row's end, the staging ring (CB, pages, pages per write batch)
    constexpr uint32_t gather_tiles = get_compile_time_arg_val(ct::GATHER_TILES);
    constexpr uint32_t gather_row_stride = get_compile_time_arg_val(ct::GATHER_ROW_STRIDE);
    constexpr bool gather_breaks = get_compile_time_arg_val(ct::GATHER_BREAKS) != 0;
    constexpr uint32_t cb_out_staging = get_compile_time_arg_val(ct::CB_STAGING);
    constexpr uint32_t staging_tiles = get_compile_time_arg_val(ct::STAGING_TILES);
    constexpr uint32_t staging_batch = get_compile_time_arg_val(ct::STAGING_BATCH);
    constexpr bool gather = gather_tiles != 0;
    static_assert(!gather || !walk_linear, "row1_gather: walked, its padding is the staging zeros");
    // split writes: noc0_share_num of every noc0_share_den pages are written on the other NoC (0: none)
    constexpr uint32_t noc0_share_num = get_compile_time_arg_val(ct::NOC0_SHARE_NUM);
    constexpr uint32_t noc0_share_den = get_compile_time_arg_val(ct::NOC0_SHARE_DEN);
    constexpr bool split_writes = noc0_share_num != 0;
    constexpr uint8_t other_noc = 1 - noc_index;
    static_assert(
        !gather || (staging_tiles % staging_batch == 0 && staging_tiles / staging_batch <= NOC_MAX_TRANSACTION_ID),
        "row1_gather: whole batches in the staging ring, one write id (1..15) per batch");
    static_assert(
        !split_writes || (noc_mode == DM_DYNAMIC_NOC && noc0_share_num <= noc0_share_den),
        "split writes: DM_DYNAMIC_NOC mode");
    // tile_stream write batching: blocks written per flush + pop (1: flush every block), <= the ring's blocks
    constexpr uint32_t flush_blocks = get_compile_time_arg_val(ct::FLUSH_BLOCKS);
    constexpr uint32_t out_ring_pages = get_compile_time_arg_val(ct::OUT_RING_PAGES);  // cb_out_tiles pages
    static_assert(flush_blocks >= 1 && flush_blocks * block_tiles <= out_ring_pages, "write batch exceeds the ring");
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();

    // ---- common runtime args: walk extents, output page-id deltas, valid cols of the right-edge tiles (row1_gather;
    // the valid-rows slot before it is unused here: the compute's packer zeroes a tile_stream output's padding) ----
    aten_compare::Walk walk;
    aten_compare::TileIndex out_page;
    uint32_t last_col_valid_cols = TILE_DIM;
    uint32_t linear_stride = 1;  // walk_linear: page-id step between this core's tiles (cyclic split: the core count)
    if constexpr (!walk_linear) {
        auto common = [](uint32_t i) { return get_common_arg_val<uint32_t>(i); };
        aten_compare::load_array(walk.ext, common, common_slot::EXT);
        aten_compare::load_array(out_page.delta, common, common_slot::OUT_DELTA);
        last_col_valid_cols = get_common_arg_val<uint32_t>(common_slot::LAST_COL_VALID_COLS);
    } else {
        linear_stride = get_common_arg_val<uint32_t>(common_slot::LINEAR_STRIDE);
    }
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common_slot::OUT_ADDR);

    // ---- per-core runtime args ----
    const uint32_t core_tiles = get_arg_val<uint32_t>(rt::CORE_TILES);
    if constexpr (!walk_linear) {
        aten_compare::load_array(walk.ctr, [](uint32_t i) { return get_arg_val<uint32_t>(i); }, rt::CTR);
    }
    out_page.idx = get_arg_val<uint32_t>(rt::OUT_IDX);

    const uint32_t out_tile_bytes = get_tile_size(cb_out_tiles);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);

    if constexpr (gather) {
        // ---- row1_gather: scatter_row0_block + store_block through the pre-zeroed staging ring ----
        static_assert(!gather || wt_level == WALK_DIMS - 1, "row1_gather walks row-major (out_H == 1)");
        const uint32_t last_wt = walk.ext[wt_level] - 1;
        const uint32_t staging_base = get_write_ptr(cb_out_staging);
        // Per-stage zones (permanent; perf_instrumentation.hpp): wr_zero_init = staging pages zeroed once,
        // wr_wait = starved on the compute, wr_scatter = one working tile's row-0 copies and the batches it completes
        // (nesting wr_slot_wait = a staging batch's earlier writes leaving L1, wr_copy_barrier = the scatter copies
        // landing, wr_issue = the batch's page writes), wr_barrier = the last writes' acks.
        {
            MaybeDeviceZoneScope("wr_zero_init");
            Noc noc;
            CircularBuffer staging_cb(cb_out_staging);
            // only the pages this core's run reaches (one per output tile until the ring wraps)
            const uint32_t used_pages = core_tiles < staging_tiles ? core_tiles : staging_tiles;
            noc.async_write_zeros(staging_cb, used_pages * out_tile_bytes);
            noc.write_zeros_l1_barrier();
        }
        noc_async_read_set_state(get_noc_addr(staging_base));  // source core of every scatter copy: this one

        uint32_t slot = 0;         // next staging page of the ring
        uint32_t batch_first = 0;  // first staging page of the batch being filled
        uint32_t batch_pages = 0;  // pages filled in it, not yet written
        uint32_t page_ids[staging_batch];
        uint32_t share_acc = 0;  // split writes: evenly spreads noc0_share_num of every noc0_share_den pages
        // a batch's write id on this kernel's NoC (from 1 up) and on the other NoC (from the top down)
        auto own_trid = [](uint32_t batch) { return batch + 1; };
        auto other_trid = [](uint32_t batch) { return NOC_MAX_TRANSACTION_ID - batch; };
        // one read barrier for the batch's copies, then its whole-page writes on the batch's write id(s)
        auto store_batch = [&]() {
            if (batch_pages == 0) {
                return;
            }
            {
                MaybeDeviceZoneScope("wr_copy_barrier");
                noc_async_read_barrier();  // the writer issues no other reads
            }
            MaybeDeviceZoneScope("wr_issue");
#ifndef ATEN_COMPARE_ABLATE_DM
            const uint32_t batch = batch_first / staging_batch;
            for (uint32_t i = 0; i < batch_pages; ++i) {
                const uint32_t src = staging_base + (batch_first + i) * out_tile_bytes;
                bool on_other_noc = false;
                if constexpr (split_writes) {
                    share_acc += noc0_share_num;
                    on_other_noc = share_acc >= noc0_share_den;
                    if (on_other_noc) {
                        share_acc -= noc0_share_den;
                    }
                }
                if (on_other_noc) {
                    noc_async_write_one_packet_with_trid(
                        src,
                        out_acc.get_noc_addr(page_ids[i], 0, other_noc),
                        out_tile_bytes,
                        other_trid(batch),
                        write_cmd_buf,
                        other_noc);
                } else {
                    noc_async_write_one_packet_with_trid(
                        src, out_acc.get_noc_addr(page_ids[i]), out_tile_bytes, own_trid(batch));
                }
            }
#endif
            batch_first = slot;
            batch_pages = 0;
        };

        uint32_t tiles_left = core_tiles;
        while (tiles_left != 0) {
            {
                MaybeDeviceZoneScope("wr_wait");
                cb_wait_front(cb_out_tiles, 1);
            }
            MaybeDeviceZoneScope("wr_scatter");
            const uint32_t result = get_read_ptr(cb_out_tiles);
            aten_compare::walk_working_tile(
                walk,
                tiles_left,
                gather_tiles,
                gather_breaks,
                [&](uint32_t j) {
                    if (slot % staging_batch == 0) {
                        // a new batch of the ring: its pages' writes from one ring turn ago must have left L1
                        MaybeDeviceZoneScope("wr_slot_wait");
                        noc_async_write_flushed_with_trid(own_trid(slot / staging_batch));
                        if constexpr (split_writes) {
                            noc_async_write_flushed_with_trid(other_trid(slot / staging_batch), other_noc);
                        }
                    }
                    const uint32_t valid_cols = walk.ctr[wt_level] == last_wt ? last_col_valid_cols : TILE_DIM;
                    scatter_row0(
                        result + aten_compare::gather_row_offset(j, gather_row_stride, OUT_ROW_BYTES),
                        staging_base + slot * out_tile_bytes,
                        valid_cols);
                    page_ids[batch_pages++] = out_page.idx;
                    if (++slot == staging_tiles) {
                        slot = 0;
                    }
                    if (slot % staging_batch == 0) {
                        store_batch();
                    }
                },
                [&](uint32_t level) { out_page.step(level); });
            store_batch();  // the working tile's last rows: its page is free once they are copied
            cb_pop_front(cb_out_tiles, 1);
        }
        {
            MaybeDeviceZoneScope("wr_barrier");
            noc_async_write_barrier();
            if constexpr (split_writes) {
                noc_async_write_barrier(other_noc);
            }
        }
        noc_async_write_set_trid(0);  // restore untagged writes, as the firmware expects
        if constexpr (split_writes) {
            noc_async_write_set_trid(0, other_noc);
        }
        return;
    }

    // Per-stage zones (permanent; perf_instrumentation.hpp): wr_wait = starved on the compute, wr_issue = the block's
    // page writes, wr_flush = the writes leaving L1 before the pop, wr_barrier = the last writes' acks. (wr_zero_init /
    // wr_zero_pad left with the padding copies, Perf 2: the compute's packer zeroes the padding inside cmp_chain.)

    const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
    uint32_t tiles_done = 0;
    WriteNocs<noc0_share_num, noc0_share_den> write_nocs;
    uint32_t page_ids[block_tiles];
    // write batching: blocks written but not yet flushed / popped stay at the front of the ring; block k lands
    // `pending` pages past the read pointer, wrapped (the ring is block-aligned, so a block never straddles its end)
    const uint32_t ring_base = get_read_ptr(cb_out_tiles);
    const uint32_t ring_end = ring_base + out_ring_pages * out_tile_bytes;
    uint32_t pending = 0;
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t first = block_idx * block_tiles;
        const uint32_t extent = (core_tiles - first) < block_tiles ? (core_tiles - first) : block_tiles;
        {
            MaybeDeviceZoneScope("wr_wait");
            cb_wait_front(cb_out_tiles, pending + extent);
        }
        uint32_t block_l1 = get_read_ptr(cb_out_tiles) + pending * out_tile_bytes;
        if (block_l1 >= ring_end) {
            block_l1 -= ring_end - ring_base;
        }

        // the page ids of the block
        for (uint32_t t = 0; t < extent; ++t) {
            page_ids[t] = out_page.idx;
            if constexpr (walk_linear) {
                out_page.idx += linear_stride;
            } else if (++tiles_done < core_tiles) {
                out_page.step(walk.advance());
            }
        }

        // store_block (split writes: noc0_share_num of every noc0_share_den pages on the other NoC)
        {
            MaybeDeviceZoneScope("wr_issue");
            uint32_t l1 = block_l1;
            for (uint32_t t = 0; t < extent; ++t) {
#ifndef ATEN_COMPARE_ABLATE_DM
                if (write_nocs.next_on_other()) {
                    noc_async_write(l1, out_acc.get_noc_addr(page_ids[t], 0, other_noc), out_tile_bytes, other_noc);
                } else {
                    noc_async_write(l1, out_acc.get_noc_addr(page_ids[t]), out_tile_bytes);
                }
#endif
                l1 += out_tile_bytes;
            }
        }
        pending += extent;
        if ((block_idx + 1) % flush_blocks == 0 || block_idx + 1 == num_blocks) {
            MaybeDeviceZoneScope("wr_flush");
            noc_async_writes_flushed();
            if constexpr (split_writes) {
                noc_async_writes_flushed(other_noc);
            }
            // one pop per block: a pop wraps the read pointer only when it lands exactly on the ring's end
            for (; pending != 0;) {
                const uint32_t n = pending < block_tiles ? pending : block_tiles;
                cb_pop_front(cb_out_tiles, n);
                pending -= n;
            }
        }
    }
    MaybeDeviceZoneScope("wr_barrier");
    noc_async_write_barrier();
    if constexpr (split_writes) {
        noc_async_write_barrier(other_noc);
    }
}
