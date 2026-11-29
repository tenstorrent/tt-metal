// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_slice writer (BRISC / NoC1): store_block.
//
// For each block: wait for one block of cb_slice_pages, write every page of the block (whole
// pages, or the output's logical rows as rotated face-row runs), flush, pop. One write barrier at
// the end so no write is in flight when the next program starts.
//
// STAGGER (bank_stagger, the reader's twin): each core stores a block's pages starting at its own page
// `rot` and wraps, so cores writing aligned ranges hit different DRAM banks at the same instant.
//
// store_block is raw NoC for the same reason as fetch_block (see the reader).

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "g6_slice_runs.hpp"

void kernel_main() {
    constexpr uint32_t cb_slice_pages = get_compile_time_arg_val(0);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(1);
    constexpr uint32_t block_pages = get_compile_time_arg_val(2);
    constexpr uint32_t tensor_out_ht_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_out_wt_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t rows_last_tile_row = get_compile_time_arg_val(5);
    constexpr bool ROW_RUNS = get_compile_time_arg_val(6) != 0;
    // The last output tile column holds <= 16 logical columns: only its face column half 0 moves.
    constexpr bool LEFT_HALF_LAST_COL = get_compile_time_arg_val(7) != 0;
    // stick_copy: pages are ROW_MAJOR sticks; page_bytes is the staging slot, not the output page.
    constexpr bool STICKS = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t out_page_bytes = get_compile_time_arg_val(9);  // output page (aligned)
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(10);    // selected bytes per stick
    // shard_gather (l1_width_sharded): pages are this core's output shard in shard order (WALK_WT tile
    // columns from output column col_base); each is stored in place into cb_out_shard, a CB on out's shard.
    constexpr bool SHARDED = get_compile_time_arg_val(11) != 0;
    constexpr uint32_t walk_wt = get_compile_time_arg_val(12);
    constexpr uint32_t cb_out_shard = get_compile_time_arg_val(13);
    constexpr bool STAGGER = get_compile_time_arg_val(14) != 0;
    // bank_affinity (the reader's twin): store every page_stride-th output page (one DRAM bank), in up to
    // two segments. COALESCE (whole-page programs only): consecutive slots of one bank in one write.
    constexpr bool AFFINE = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t page_stride = get_compile_time_arg_val(16);
    constexpr bool COALESCE = get_compile_time_arg_val(17) != 0;
    constexpr auto out_args = TensorAccessorArgs<18>();
    static_assert(!AFFINE || !(STAGGER || SHARDED), "bank_affinity walks plain interleaved pages");
    static_assert(
        !COALESCE || (AFFINE && page_stride == NUM_DRAM_BANKS && !(ROW_RUNS || LEFT_HALF_LAST_COL || STICKS)),
        "coalesced writes need whole pages on consecutive slots of one DRAM bank");
    static_assert(!(SHARDED && STICKS), "shard_gather is a tile walk");

    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t row_offset_in_tile = get_common_arg_val<uint32_t>(1);
    const uint32_t stick_byte_offset = get_common_arg_val<uint32_t>(2);

    const uint32_t core_start_page = get_arg_val<uint32_t>(0);
    const uint32_t core_pages = get_arg_val<uint32_t>(1);
    const uint32_t col_base = SHARDED ? get_arg_val<uint32_t>(4) : 0;
    [[maybe_unused]] const uint32_t rot = STAGGER ? get_arg_val<uint32_t>(5) : 0;

    // Output position of the next page to store: page index plus its (tile row, tile column) in the walk.
    struct Pos {
        uint32_t out_page;
        uint32_t th;
        uint32_t tw;
        void advance() {
            ++out_page;
            if constexpr (ROW_RUNS || LEFT_HALF_LAST_COL || SHARDED) {
                if (++tw == walk_wt) {
                    tw = 0;
                    if (++th == tensor_out_ht_tiles) {
                        th = 0;
                    }
                }
            }
        }
    };
    using WritePos =
        std::conditional_t<AFFINE, g6_slice::SegmentedWalk<Pos, page_stride>, g6_slice::UnsegmentedWalk<Pos>>;
    WritePos pos;
    pos.out_page = core_start_page;
    pos.th = get_arg_val<uint32_t>(2);
    pos.tw = get_arg_val<uint32_t>(3);
    if constexpr (AFFINE) {
        // Segment 1 length, then segment 2's start (output page, th, tw).
        pos.seg_left = get_arg_val<uint32_t>(6);
        pos.next.out_page = get_arg_val<uint32_t>(7);
        pos.next.th = get_arg_val<uint32_t>(8);
        pos.next.tw = get_arg_val<uint32_t>(9);
    }

    const auto out = TensorAccessor(out_args, out_addr, out_page_bytes);
    // stick_copy: where the reader left each stick's selection inside its slot (write-aligned).
    [[maybe_unused]] const uint32_t stick_land =
        STICKS ? g6_slice::stick_write_land(stick_byte_offset, get_read_ptr(cb_slice_pages)) : 0;

    // Host-built run lists (see the reader), from common runtime arg WRITER_RUNS_SLOT: 0 store_full, 1 store_last,
    // 2 store_full_narrow, 3 store_last_narrow. Each run is widened to WRITE_ALIGN-byte destination boundaries over
    // padding rows: whole DRAM write atoms (w1390: 2 x 32 B partial writes 10.8 us vs 2 x 64 B aligned 6.3 us).
    auto list_at = [](uint32_t k) {
        return g6_slice::PackedRuns(get_common_arg_addr(g6_slice::WRITER_RUNS_SLOT + k * g6_slice::RUN_LIST_WORDS));
    };
    [[maybe_unused]] const g6_slice::PackedRuns store_full = list_at(0), store_last = list_at(1);
    [[maybe_unused]] const g6_slice::PackedRuns store_full_narrow = list_at(2), store_last_narrow = list_at(3);

    [[maybe_unused]] const uint32_t out_shard_l1 = SHARDED ? get_write_ptr(cb_out_shard) : 0;
    // NoC address of byte `offset` of output page `page` (shard_gather: page = index in this core's shard).
    auto dst_addr = [&](uint32_t page, uint32_t offset) -> uint64_t {
        if constexpr (SHARDED) {
            return get_noc_addr(out_shard_l1 + page * page_bytes + offset);
        } else {
            return out.get_noc_addr(page, offset);
        }
    };
    auto issue_runs = [&](const auto& runs, uint32_t page_l1, uint32_t page) {
        const uint64_t base = dst_addr(page, 0);  // one address translation per page
#pragma GCC unroll 8
        for (uint32_t r = 0; r < runs.count; ++r) {
            const g6_slice::ByteRun run = runs.runs[r];
            noc_async_write<page_bytes>(page_l1 + run.src_offset, base + run.dst_offset, run.bytes);
        }
    };

    // store_page: every write of one output page from its staging slot.
    auto store_page = [&](const Pos& q, uint32_t page_l1) {
        if constexpr (ROW_RUNS || LEFT_HALF_LAST_COL || SHARDED) {
            const bool last_row = q.th == tensor_out_ht_tiles - 1;
            const uint32_t col = col_base + q.tw;
            if (SHARDED && col >= tensor_out_wt_tiles) {
                // padding column of a partial last shard: nothing to store
            } else if (LEFT_HALF_LAST_COL && col == tensor_out_wt_tiles - 1) {
                issue_runs(last_row ? store_last_narrow : store_full_narrow, page_l1, q.out_page);
            } else if constexpr (ROW_RUNS) {
                issue_runs(last_row ? store_last : store_full, page_l1, q.out_page);
            } else {
                noc_async_write<page_bytes>(page_l1, dst_addr(q.out_page, 0), page_bytes);
            }
        } else if constexpr (STICKS) {
            noc_async_write<page_bytes>(page_l1 + stick_land, out.get_noc_addr(q.out_page), stick_bytes);
        } else {
            noc_async_write<page_bytes>(page_l1, out.get_noc_addr(q.out_page), page_bytes);
        }
    };
    auto store_pages = [&](WritePos& q, uint32_t p0, uint32_t p1, uint32_t block_l1) {
        if constexpr (COALESCE) {
            // Output page p + 1 continues the run when it is the next slot of the same bank.
            uint32_t run_l1 = block_l1 + p0 * page_bytes;
            uint32_t run_page = q.out_page;
            uint32_t run_pages = 0;
            for (uint32_t p = p0; p < p1; ++p) {
                if (run_pages != 0 && q.out_page != run_page + run_pages * page_stride) {
                    noc_async_write(run_l1, out.get_noc_addr(run_page), run_pages * page_bytes);
                    run_l1 += run_pages * page_bytes;
                    run_page = q.out_page;
                    run_pages = 0;
                }
                ++run_pages;
                q.advance();
            }
            if (run_pages != 0) {
                noc_async_write(run_l1, out.get_noc_addr(run_page), run_pages * page_bytes);
            }
        } else {
            for (uint32_t p = p0; p < p1; ++p) {
                store_page(q, block_l1 + p * page_bytes);
                q.advance();
            }
        }
    };

    const uint32_t num_blocks = (core_pages + block_pages - 1) / block_pages;
    uint32_t pages_left = core_pages;
    // trid_overlap_rw (perf experiment): the reader's twin. Store each group as soon as it is pushed
    // (cumulative cb_wait_front within the block; no slot is reused inside the block, so one flush + one
    // pop per block as before). Must compute group_pages exactly like the reader.
#ifdef G6_GROUP
    constexpr uint32_t group_cfg = G6_GROUP;
#else
    constexpr uint32_t group_cfg = 0xFFFFFFFFu;
#endif
    constexpr uint32_t T_IDS = NOC_MAX_TRANSACTION_ID;
    constexpr uint32_t group_pages_raw =
        group_cfg == 0 ? (block_pages + T_IDS - 1) / T_IDS : (group_cfg < block_pages ? group_cfg : block_pages);
    constexpr uint32_t group_pages = group_pages_raw == 0 ? 1 : group_pages_raw;
    // The reader groups unless it runs the trid ring or a mode with a per-block post-pass; the writer has no
    // read_trids / W_SHIFT / BLOCK_ROWS args, so the host passes G6_WRITER_GROUPED_OFF for those programs.
#ifdef G6_WRITER_GROUPED_OFF
    constexpr bool GROUPED = false;
#else
    constexpr bool GROUPED = group_cfg != 0xFFFFFFFFu && !(STAGGER || COALESCE);
#endif
    if constexpr (GROUPED) {
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t n = pages_left < block_pages ? pages_left : block_pages;
            pages_left -= n;
            uint32_t block_l1 = 0;
            for (uint32_t p0 = 0; p0 < n; p0 += group_pages) {
                const uint32_t p1 = p0 + group_pages < n ? p0 + group_pages : n;
                {
                    G6_ZONE("G6_CB_WAIT");
                    cb_wait_front(cb_slice_pages, p1);
                }
                block_l1 = get_read_ptr(cb_slice_pages);
                G6_ZONE("G6_WRITE_ISSUE");
                store_pages(pos, p0, p1, block_l1);
            }
            {
                G6_ZONE("G6_WRITE_FLUSH");
                noc_async_writes_flushed();
            }
            cb_wait_front(cb_slice_pages, block_pages);  // ragged block: the reader's last push fills it
            cb_pop_front(cb_slice_pages, block_pages);
        }
        G6_ZONE("G6_WRITE_BARRIER");
        noc_async_write_barrier();
        return;
    }
    for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
        const uint32_t pages_this_block = pages_left < block_pages ? pages_left : block_pages;
        pages_left -= pages_this_block;

        {
            G6_ZONE("G6_CB_WAIT");
            cb_wait_front(cb_slice_pages, block_pages);
        }
        // store_block
        {
            G6_ZONE("G6_WRITE_ISSUE");
            const uint32_t block_l1 = get_read_ptr(cb_slice_pages);
            if constexpr (STAGGER) {
                const uint32_t n = pages_this_block;
                const uint32_t r = rot < n ? rot : rot % n;
                WritePos head = pos;
                for (uint32_t p = 0; p < r; ++p) {
                    pos.advance();
                }
                store_pages(pos, r, n, block_l1);  // pos ends past page n - 1
                store_pages(head, 0, r, block_l1);
            } else {
                store_pages(pos, 0, pages_this_block, block_l1);
            }
        }
        {
            // The reader refills this slot after the pop: the writes must have left L1 first.
            G6_ZONE("G6_WRITE_FLUSH");
            noc_async_writes_flushed();
        }
        cb_pop_front(cb_slice_pages, block_pages);
    }

    G6_ZONE("G6_WRITE_BARRIER");
    noc_async_write_barrier();
}
