// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_binary writer (RISCV_0 / NoC1) — block operation `store_block`.
//
// Per block of `block_tiles` output tiles (the last block may be ragged), drained in handoff sub-blocks of
// `subblock_tiles` (host HANDOFF_TILES_CAP): one wait, the sub-block's page writes issued back-to-back, one flush (the
// CB slots may be recycled once the writes have left L1), one pop. A sub-block is written as soon as compute has
// packed it, so the block's first writes overlap compute on its later tiles. A single write barrier at the end
// guarantees every write has landed before the kernel retires.
// Perf-only ablation: -DATEN_BINARY_ABLATE_DM drops the page writes (CB sync kept).
//
// Both NoCs (Perf 2; the reader's header has the whole scheme): with q = (t + t / NUM_DRAM_BANKS) & 3 over flat tile
// t, output page t is written on the OTHER NoC (NoC0) iff q == 1, through NoC0's write command buffer, which the reader
// never programs (it only reads). Both kernels stay in DM_DEDICATED_NOC; each NoC carries one kernel's reads and the
// other's writes (DataMovement1XXConfig::dedicated_noc_sharing = SHARED_DISJOINT_TRAFFIC). RULE: this kernel must never
// issue a NoC read. The same cores split as in the reader: every core of a pipelined program, and in a 1-2 tile/core
// program the cores with fewer tiles than the block; none when the host turns the split off (CT arg `noc_split`).
//
// Device zones (MaybeDeviceZoneScope, permanent; free unless the device profiler is on), per sub-block:
//   writer_wait     cb_wait_front on the out ring: starved on compute (or, transitively, the reader)
//   writer_issue    the sub-block's page writes issued plus the flush (the writes leaving L1)
// and once at the end writer_barrier (every write acknowledged). Budget: ~125 zone executions per RISC, so the
// per-sub-block zones cover ~60 sub-blocks per core.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_binary/device/kernels/aten_binary_args.hpp"

void kernel_main() {
    namespace wct = ::aten_binary::writer_ct;
    namespace wcm = ::aten_binary::writer_common;
    namespace wrt = ::aten_binary::writer_rt;
    // ---- Compile-time args ----
    constexpr uint32_t cb_out_tiles = get_compile_time_arg_val(wct::CB_OUT);
    constexpr uint32_t block_tiles = get_compile_time_arg_val(wct::BLOCK_TILES);
    // compute->writer handoff (HANDOFF_TILES_CAP)
    constexpr uint32_t subblock_tiles = get_compile_time_arg_val(wct::SUBBLOCK_TILES);
    static_assert(
        subblock_tiles >= 1 && subblock_tiles <= block_tiles, "aten_binary: 1 <= subblock_tiles <= block_tiles");
    // Column walk (host ROW_COL_WALK, the reader's twin): out's pages follow (image, tile_col, tile_row), r fastest.
    constexpr bool col_walk = get_compile_time_arg_val(wct::COL_WALK) != 0;
    constexpr bool noc_split = get_compile_time_arg_val(wct::NOC_SPLIT) != 0;  // host NOC_SPLIT (the reader's twin)
    constexpr auto out_args = TensorAccessorArgs<wct::COUNT>();

    // ---- Runtime args ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(wcm::OUT_ADDR);
    const uint32_t core_start_tile = get_arg_val<uint32_t>(wrt::CORE_START_TILE);
    const uint32_t core_flat_tiles = get_arg_val<uint32_t>(wrt::CORE_FLAT_TILES);
    // Column walk: tile_cols, tile_rows (common), r0, c0, the core's first out page (per core).
    [[maybe_unused]] uint32_t cols = 0, rows = 0, r = 0, c = 0, page = 0;
    if constexpr (col_walk) {
        cols = get_common_arg_val<uint32_t>(wcm::TILE_COLS);
        rows = get_common_arg_val<uint32_t>(wcm::TILE_ROWS);
        r = get_arg_val<uint32_t>(wrt::R0);
        c = get_arg_val<uint32_t>(wrt::C0);
        page = get_arg_val<uint32_t>(wrt::A_PAGE0);
    }

    const uint32_t page_bytes = get_tile_size(cb_out_tiles);
    const auto out_accessor = TensorAccessor(out_args, out_addr, page_bytes);

    // Both NoCs (header). In dedicated mode the firmware re-syncs only this RISC's own NoC's counters at entry: start
    // the other NoC's write counts from its NIU (the reader issues no writes there).
    const uint8_t noc_def = noc_index;
    const uint8_t noc_oth = 1 - noc_index;
    const bool split = noc_split && (subblock_tiles < block_tiles || core_flat_tiles < block_tiles);
    if (split) {
        noc_nonposted_writes_num_issued[noc_oth] = NOC_STATUS_READ_REG(noc_oth, NIU_MST_NONPOSTED_WR_REQ_SENT);
        noc_nonposted_writes_acked[noc_oth] = NOC_STATUS_READ_REG(noc_oth, NIU_MST_WR_ACK_RECEIVED);
    }

    const uint32_t core_end_tile = core_start_tile + core_flat_tiles;
    for (uint32_t block_start = core_start_tile; block_start < core_end_tile; block_start += block_tiles) {
        const uint32_t block_extent =
            (core_end_tile - block_start < block_tiles) ? (core_end_tile - block_start) : block_tiles;

        // Drain the block in handoff sub-blocks: each is written as soon as compute has packed it, so the block's
        // first writes overlap compute on its later tiles. == block_tiles: one wait / flush / pop per block.
        for (uint32_t s0 = 0; s0 < block_extent; s0 += subblock_tiles) {
            const uint32_t n = (block_extent - s0 < subblock_tiles) ? block_extent - s0 : subblock_tiles;
            {
                MaybeDeviceZoneScope("writer_wait");
                cb_wait_front(cb_out_tiles, n);
            }
            {
                MaybeDeviceZoneScope("writer_issue");
                uint32_t out_l1 = get_read_ptr(cb_out_tiles);
                for (uint32_t j = 0; j < n; ++j) {
                    // The NoC split keys on the walk position t (as in the reader), the page on the walk order.
                    const uint32_t t = block_start + s0 + j;
                    [[maybe_unused]] const uint32_t out_page = col_walk ? page : t;
#ifndef ATEN_BINARY_ABLATE_DM
                    const uint8_t wn = (split && ((t + t / NUM_DRAM_BANKS) & 3) == 1) ? noc_oth : noc_def;
                    noc_async_write_page(out_page, out_accessor, out_l1, 0, 0, wn);
#endif
                    if constexpr (col_walk) {
                        page += cols;
                        if (++r == rows) {
                            r = 0;
                            page += 1 - rows * cols;  // row 0 of the next column (mod 2^32)
                            if (++c == cols) {
                                c = 0;
                                page += rows * cols - cols;  // the next image's first page
                            }
                        }
                    }
                    out_l1 += page_bytes;
                }
                noc_async_writes_flushed();
                if (split) {
                    noc_async_writes_flushed(noc_oth);
                }
            }
            cb_pop_front(cb_out_tiles, n);
        }
    }
    MaybeDeviceZoneScope("writer_barrier");
    noc_async_write_barrier();
    if (split) {
        noc_async_write_barrier(noc_oth);
    }
#if ASSERT_ENABLED
    // Builds with kernel asserts check this RISC's NoC counters against the NIUs' at kernel end: every write is
    // acknowledged and every reader NoC1 read has landed (each fed an output tile written above), so re-sync, then
    // raise the reader's done flag (it re-syncs its own counters after it).
    ncrisc_noc_counters_init();
    if (split) {
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(ATEN_BINARY_DONE_SEM)) = 1;
    }
#endif
}
