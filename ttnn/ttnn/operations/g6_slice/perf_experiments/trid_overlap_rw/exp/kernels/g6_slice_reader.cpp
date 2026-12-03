// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_slice reader (NCRISC / NoC0): fetch_block (+ realign_columns_block in col_realign).
//
// For each block of `block_pages` output pages: reserve one block of cb_slice_pages, issue the
// reads of every page of the block back to back, one barrier, push. Rows land at their natural
// in-tile positions (see g6_slice_runs.hpp); the writer applies the row rotation.
//
// Two perf knobs (both off = the plain loop above):
//  - READ_TRIDS = T >= 2 (trid_double_issue): block k is tagged with transaction id (k % T) + 1 and only
//    the OLDEST block is retired (per-id barrier), so T blocks stay on the wire across every wait instead
//    of the queue draining at each block. The CB write pointer lags the in-flight blocks, so block k lands
//    `in_flight` slots past it (wrapped by hand) after reserving in_flight + 1 blocks.
//  - STAGGER (bank_stagger): each core issues a block's pages starting at its own page `rot` and wraps,
//    so cores walking aligned ranges hit different DRAM banks at the same instant. Landing slots do not
//    move, so the writer (which rotates its own stores the same way) sees the same block.
//
// fetch_block is raw NoC: no kernel_lib dataflow helper gathers runs of byte offsets from a
// TensorAccessor page sequence into a CB block (op_design.md, "Helpers considered and rejected").

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/tile_column_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "g6_slice_runs.hpp"

void kernel_main() {
    constexpr uint32_t cb_slice_pages = get_compile_time_arg_val(0);
    constexpr uint32_t cb_right_col_tile = get_compile_time_arg_val(1);
    constexpr uint32_t page_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t block_pages = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_in_ht_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t tensor_in_wt_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t in_lead1_extent = get_compile_time_arg_val(6);
    constexpr uint32_t tensor_out_ht_tiles = get_compile_time_arg_val(7);
    constexpr uint32_t tensor_out_wt_tiles = get_compile_time_arg_val(8);
    constexpr uint32_t out_lead1_extent = get_compile_time_arg_val(9);
    constexpr uint32_t rows_last_tile_row = get_compile_time_arg_val(10);
    constexpr uint32_t cols_last_tile_col = get_compile_time_arg_val(11);
    constexpr bool ROW_RUNS = get_compile_time_arg_val(12) != 0;
    constexpr bool W_SHIFT = get_compile_time_arg_val(13) != 0;
    // The last output tile column holds <= 16 logical columns: only its face column half 0 moves.
    constexpr bool LEFT_HALF_LAST_COL = get_compile_time_arg_val(14) != 0;
    // stick_copy: pages are ROW_MAJOR sticks, the walk's "tiles" are one stick (wt = 1), and
    // page_bytes is the staging slot (STICK_SLOT_ALIGN multiple), not the input page.
    constexpr bool STICKS = get_compile_time_arg_val(15) != 0;
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(16);  // input page (aligned)
    constexpr uint32_t stick_bytes = get_compile_time_arg_val(17);   // selected bytes per stick
    // shard_gather (l1_width_sharded): the walk covers one output shard (WALK_WT = shard width in tiles,
    // starting at output tile column col_base); a source tile in this core's own x shard is read in place
    // from cb_x_shard (a CB on x's shard), only tiles of other shards go through the sharded accessor.
    constexpr bool SHARDED = get_compile_time_arg_val(18) != 0;
    constexpr uint32_t walk_wt = get_compile_time_arg_val(19);
    // device_begin_copy: starts[begin_slot] is read on device; min(idx / 32, begin_clamp_q) quanta of
    // begin_unit_pages input pages (or begin_unit_bytes of each stick) are added to the walk.
    constexpr bool DEVICE_BEGIN = get_compile_time_arg_val(20) != 0;
    constexpr uint32_t begin_slot = get_compile_time_arg_val(21);
    constexpr uint32_t begin_unit_pages = get_compile_time_arg_val(22);
    constexpr uint32_t begin_unit_bytes = get_compile_time_arg_val(23);
    constexpr uint32_t begin_clamp_q = get_compile_time_arg_val(24);
    constexpr uint32_t starts_page_bytes = get_compile_time_arg_val(25);
    constexpr uint32_t starts_bytes = get_compile_time_arg_val(26);
    constexpr uint32_t cb_x_shard = get_compile_time_arg_val(27);
    constexpr uint32_t read_trids = get_compile_time_arg_val(28);  // 0 = one full barrier per block
    constexpr uint32_t cb_depth = get_compile_time_arg_val(29);    // blocks in cb_slice_pages
    constexpr bool STAGGER = get_compile_time_arg_val(30) != 0;
    // block_rows (bfloat8_b / bfloat4_b, rows not tile-aligned): fetch the whole upper input tile into the
    // page slot and, when the output tile draws from it, the whole tile below into cb_right_col_tile; then
    // re-compose the rows (face rows + shared-exponent bytes) in place. The writer stores whole pages.
    constexpr bool BLOCK_ROWS = get_compile_time_arg_val(31) != 0;
    // bank_affinity: this core walks only pages of one DRAM bank (every page_stride-th output page, whose
    // input page sits on the same bank), in up to two segments. COALESCE (whole-page programs only): a run
    // of input pages that are consecutive slots of one bank is fetched with one read.
    constexpr bool AFFINE = get_compile_time_arg_val(32) != 0;
    constexpr uint32_t page_stride = get_compile_time_arg_val(33);
    constexpr bool COALESCE = get_compile_time_arg_val(34) != 0;
    constexpr auto x_args = TensorAccessorArgs<35>();
    [[maybe_unused]] constexpr auto starts_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(!(SHARDED && STICKS), "shard_gather is a tile walk");
    static_assert(!(LEFT_HALF_LAST_COL && W_SHIFT), "col_realign picks its own face halves");
    static_assert(!STICKS || !(ROW_RUNS || W_SHIFT || LEFT_HALF_LAST_COL), "stick_copy has no tile geometry");
    static_assert(
        read_trids == 0 || (read_trids >= 2 && read_trids <= cb_depth && read_trids <= NOC_MAX_TRANSACTION_ID));
    static_assert(
        read_trids == 0 || !(W_SHIFT || BLOCK_ROWS), "cb_right_col_tile holds one block: keep the full barrier");
    static_assert(
        !BLOCK_ROWS || !(ROW_RUNS || W_SHIFT || LEFT_HALF_LAST_COL || STICKS), "block_rows moves whole tiles");
    static_assert(
        read_trids == 0 ||
            block_pages * (ROW_RUNS || LEFT_HALF_LAST_COL ? g6_slice::MAX_RUNS : 1) <= NOC_MAX_TRANSACTION_ID_COUNT,
        "a block's reads exceed the per-id pending-read counter");
    static_assert(!AFFINE || !(STAGGER || SHARDED || DEVICE_BEGIN), "bank_affinity walks plain interleaved pages");
    static_assert(
        !COALESCE || (AFFINE && page_stride == NUM_DRAM_BANKS && !(ROW_RUNS || LEFT_HALF_LAST_COL || BLOCK_ROWS)),
        "coalesced reads need whole pages on consecutive slots of one DRAM bank");
    static_assert(!W_SHIFT || page_bytes == 2048 || page_bytes == 4096, "column realign needs 16- or 32-bit elements");

    using BlockRows = g6_slice::BlockTileRows<BLOCK_ROWS ? page_bytes : g6_slice::BLOCK_EXP_BYTES + 1024>;
    using Walk = g6_slice::OutPageWalk<
        tensor_in_ht_tiles,
        tensor_in_wt_tiles,
        in_lead1_extent,
        tensor_out_ht_tiles,
        walk_wt,
        out_lead1_extent>;
    using ReadWalk =
        std::conditional_t<AFFINE, g6_slice::SegmentedWalk<Walk, page_stride>, g6_slice::UnsegmentedWalk<Walk>>;

    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t lead_begin0 = get_common_arg_val<uint32_t>(1);
    const uint32_t lead_begin1 = get_common_arg_val<uint32_t>(2);
    const uint32_t first_input_tile_row = get_common_arg_val<uint32_t>(3);
    const uint32_t row_offset_in_tile = get_common_arg_val<uint32_t>(4);
    const uint32_t first_input_tile_col = get_common_arg_val<uint32_t>(5);
    const uint32_t col_offset_in_tile = get_common_arg_val<uint32_t>(6);
    uint32_t stick_byte_offset = get_common_arg_val<uint32_t>(7);

    const uint32_t core_pages = get_arg_val<uint32_t>(0);
    const uint32_t o0 = get_arg_val<uint32_t>(1);

    ReadWalk walk;
    walk.o1 = get_arg_val<uint32_t>(2);
    walk.th = get_arg_val<uint32_t>(3);
    walk.tw = get_arg_val<uint32_t>(4);
    // shard_gather: first output tile column of this core's shard, and the shard's index.
    const uint32_t col_base = SHARDED ? get_arg_val<uint32_t>(5) : 0;
    [[maybe_unused]] const uint32_t my_shard = get_arg_val<uint32_t>(6);
    // STAGGER: first page of every block this core issues (0 <= rot < block_pages).
    [[maybe_unused]] const uint32_t rot = STAGGER ? get_arg_val<uint32_t>(7) : 0;
    auto in_page_of = [&](uint32_t a0, const Walk& w) {
        return (((lead_begin0 + a0) * in_lead1_extent + lead_begin1 + w.o1) * tensor_in_ht_tiles +
                first_input_tile_row + w.th) *
                   tensor_in_wt_tiles +
               first_input_tile_col + col_base + w.tw;
    };
    walk.in_page = in_page_of(o0, walk);
    if constexpr (AFFINE) {
        // Segment 1 length, then segment 2's start (o0, o1, th, tw).
        walk.seg_left = get_arg_val<uint32_t>(8);
        walk.next.o1 = get_arg_val<uint32_t>(10);
        walk.next.th = get_arg_val<uint32_t>(11);
        walk.next.tw = get_arg_val<uint32_t>(12);
        walk.next.in_page = in_page_of(get_arg_val<uint32_t>(9), walk.next);
    }

    const auto x = TensorAccessor(x_args, x_addr, x_page_bytes);
    [[maybe_unused]] const uint32_t x_shard_l1 = SHARDED ? get_read_ptr(cb_x_shard) : 0;

    if constexpr (DEVICE_BEGIN) {
        // Prologue: the starts page lands in slot 0 of cb_slice_pages (free until the first reserve),
        // at the source address mod the NoC read alignment.
        G6_ZONE("G6_BEGIN_READ");
        const auto starts = TensorAccessor(starts_args, get_common_arg_val<uint32_t>(8), starts_page_bytes);
        const uint32_t scratch = get_write_ptr(cb_slice_pages);
        const uint32_t land = scratch + g6_slice::stick_read_land(0, scratch);
        noc_async_read(starts.get_noc_addr(0), land, starts_bytes);
        noc_async_read_barrier();
        uint32_t quanta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(land)[begin_slot] / g6_slice::TILE_DIM;
        quanta = quanta < begin_clamp_q ? quanta : begin_clamp_q;  // reads stay inside x for any value
        walk.in_page += quanta * begin_unit_pages;
        stick_byte_offset += quanta * begin_unit_bytes;
    }

    // NoC address of byte `offset` of input tile `tile`: this core's own shard in place, else the accessor.
    auto src_addr = [&](uint32_t tile, uint32_t offset) -> uint64_t {
        if constexpr (SHARDED) {
            const uint32_t tc = tile % tensor_in_wt_tiles;
            const uint32_t shard = tc / walk_wt;
            if (shard == my_shard) {
                const uint32_t local_tile = (tile / tensor_in_wt_tiles) * walk_wt + tc - shard * walk_wt;
                return get_noc_addr(x_shard_l1 + local_tile * page_bytes + offset);
            }
        }
        return x.get_noc_addr(tile, offset);
    };
    // Output tile column of the walk position (shard_gather: a partial last shard has padding columns).
    auto out_col = [&](const Walk& w) { return col_base + w.tw; };

    // Issues one run list for the output page whose upper input tile is `first_tile`.
    auto issue_runs = [&](const auto& runs, uint32_t first_tile, uint32_t page_l1) {
        // One address translation per source tile (a tile is contiguous in its bank / shard);
        // runs add their byte offset to it.
        const uint64_t upper = src_addr(first_tile, 0);
        uint64_t lower = 0;
        bool have_lower = false;
#pragma GCC unroll 8
        for (uint32_t r = 0; r < runs.count; ++r) {
            const g6_slice::ByteRun run = runs.runs[r];
            if (run.src_tile != 0 && !have_lower) {
                lower = src_addr(first_tile + tensor_in_wt_tiles, 0);
                have_lower = true;
            }
            noc_async_read<page_bytes>(
                (run.src_tile ? lower : upper) + run.src_offset, page_l1 + run.dst_offset, run.bytes);
        }
    };

    // Row classes: every tile row but an image's last has 32 output rows. Column classes (narrow):
    // the last tile column when LEFT_HALF_LAST_COL.
    [[maybe_unused]] uint32_t stick_land = 0, stick_shift = 0;
    if constexpr (STICKS) {
        stick_land = g6_slice::stick_read_land(stick_byte_offset, get_write_ptr(cb_slice_pages));
        stick_shift = stick_land - g6_slice::stick_write_land(stick_byte_offset, get_write_ptr(cb_slice_pages));
    }
    // Run lists (row_runs / col_realign / narrow last column) depend only on (off, rv, column halves, c), all
    // known on the host: g6_slice_program_descriptor.py builds them (spans of one tile with the same shift merged
    // over junk gaps <= READ_MERGE_GAP) and packs them into common runtime args from READER_RUNS_SLOT, read in
    // place here. No device build (Perf 1, shift_runs: it cost ~650 ns per RISC), and one program for every begin
    // (begins stay runtime arguments). Reader lists: 0 fetch_full, 1 fetch_last, 2 right_full, 3 right_last,
    // 4 fetch_full_narrow, 5 fetch_last_narrow.
    auto list_at = [](uint32_t k) {
        return g6_slice::PackedRuns(get_common_arg_addr(g6_slice::READER_RUNS_SLOT + k * g6_slice::RUN_LIST_WORDS));
    };
    [[maybe_unused]] const g6_slice::PackedRuns fetch_full = list_at(0), fetch_last = list_at(1);
    [[maybe_unused]] const g6_slice::PackedRuns right_full = list_at(2), right_last = list_at(3);
    [[maybe_unused]] const g6_slice::PackedRuns fetch_full_narrow = list_at(4), fetch_last_narrow = list_at(5);
    [[maybe_unused]] const bool last_col_needs_right = cols_last_tile_col + col_offset_in_tile > g6_slice::TILE_DIM;

    // fetch_page: every read of one output page (at walk position `w`) into its staging slot(s).
    auto fetch_page = [&](const Walk& w, uint32_t page_l1, [[maybe_unused]] uint32_t right_page_l1) {
        const bool last_col = out_col(w) == tensor_out_wt_tiles - 1;
        if (SHARDED && out_col(w) >= tensor_out_wt_tiles) {
            // padding column of a partial last shard: nothing to move
        } else if constexpr (STICKS) {
            // Exactly the selected bytes of the input stick, never the whole stick.
            noc_async_read<page_bytes>(x.get_noc_addr(w.in_page, stick_byte_offset), page_l1 + stick_land, stick_bytes);
        } else if constexpr (BLOCK_ROWS) {
            noc_async_read<page_bytes>(src_addr(w.in_page, 0), page_l1, page_bytes);
            if ((w.last_tile_row() ? rows_last_tile_row : g6_slice::TILE_DIM) + row_offset_in_tile >
                g6_slice::TILE_DIM) {
                noc_async_read<page_bytes>(src_addr(w.in_page + tensor_in_wt_tiles, 0), right_page_l1, page_bytes);
            }
        } else if (LEFT_HALF_LAST_COL && last_col) {
            issue_runs(w.last_tile_row() ? fetch_last_narrow : fetch_full_narrow, w.in_page, page_l1);
        } else if constexpr (ROW_RUNS) {
            issue_runs(w.last_tile_row() ? fetch_last : fetch_full, w.in_page, page_l1);
            if constexpr (W_SHIFT) {
                if (!last_col || last_col_needs_right) {
                    issue_runs(w.last_tile_row() ? right_last : right_full, w.in_page + 1, right_page_l1);
                }
            }
        } else {
            noc_async_read<page_bytes>(src_addr(w.in_page, 0), page_l1, page_bytes);
        }
    };
    // Pages [p0, p1) of a block, walking `w` forward from page p0's position.
    auto fetch_pages = [&](ReadWalk& w, uint32_t p0, uint32_t p1, uint32_t block_l1, uint32_t right_l1) {
        if constexpr (COALESCE) {
            // Page p + 1 continues the run when its input page is the next slot of the same bank
            // (page + NUM_DRAM_BANKS); its CB slot always follows page p's.
            uint32_t run_l1 = block_l1 + p0 * page_bytes;
            uint32_t run_page = w.in_page;
            uint32_t run_pages = 0;
            for (uint32_t p = p0; p < p1; ++p) {
                if (run_pages != 0 && w.in_page != run_page + run_pages * page_stride) {
                    noc_async_read(x.get_noc_addr(run_page), run_l1, run_pages * page_bytes);
                    run_l1 += run_pages * page_bytes;
                    run_page = w.in_page;
                    run_pages = 0;
                }
                ++run_pages;
                w.advance();
            }
            if (run_pages != 0) {
                noc_async_read(x.get_noc_addr(run_page), run_l1, run_pages * page_bytes);
            }
        } else {
            for (uint32_t p = p0; p < p1; ++p) {
                fetch_page(w, block_l1 + p * page_bytes, right_l1 + p * page_bytes);
                w.advance();
            }
        }
    };
    // fetch_block: issue the n pages of the next block (leaves `walk` at the following block).
    auto fetch_block = [&](uint32_t block_l1, uint32_t right_l1, uint32_t n) {
        G6_ZONE("G6_FETCH_ISSUE");
        if constexpr (STAGGER) {
            const uint32_t r = rot < n ? rot : rot % n;
            ReadWalk head = walk;
            for (uint32_t p = 0; p < r; ++p) {
                walk.advance();
            }
            fetch_pages(walk, r, n, block_l1, right_l1);  // walk ends past page n - 1
            fetch_pages(head, 0, r, block_l1, right_l1);
        } else {
            fetch_pages(walk, 0, n, block_l1, right_l1);
        }
    };
    [[maybe_unused]] ReadWalk block_head = walk;  // block_rows: walk position of the block being fetched
    // finish_block: RISC-V post-processing of a landed block, in place (after its reads completed).
    // realign_sticks_block: a selection whose source offset is not write-aligned slides down by
    // stick_shift bytes (ascending, so each element is read before it is overwritten).
    // realign_columns_block: ascending columns (column j + c >= j is read before it is overwritten).
    auto finish_block =
        [&]([[maybe_unused]] uint32_t block_l1, [[maybe_unused]] uint32_t right_l1, [[maybe_unused]] uint32_t n) {
            if constexpr (STICKS) {
                if (stick_shift != 0) {
                    G6_ZONE("G6_STICK_REALIGN");
                    uint32_t page_l1 = block_l1 + stick_land;
                    for (uint32_t p = 0; p < n; ++p) {
                        g6_slice::shift_bytes_down(page_l1, stick_shift, stick_bytes);
                        page_l1 += page_bytes;
                    }
                }
            }
            if constexpr (BLOCK_ROWS) {
                // Rows sourced from a tile that was not fetched (past rv in an image's last tile row) are
                // padding: only full tile rows and last rows that reach the tile below read it.
                G6_ZONE("G6_BLOCK_ROW_REALIGN");
                // Slot p holds page p of the block in walk order (bank_stagger only rotates issue order).
                uint32_t page_l1 = block_l1;
                uint32_t right_page_l1 = right_l1;
                const uint32_t upper_rows = g6_slice::TILE_DIM - row_offset_in_tile;
                ReadWalk w = block_head;
                for (uint32_t p = 0; p < n && row_offset_in_tile != 0; ++p) {
                    const uint32_t rv = w.last_tile_row() ? rows_last_tile_row : g6_slice::TILE_DIM;
                    BlockRows::realign(page_l1, right_page_l1, row_offset_in_tile, rv > upper_rows ? rv : upper_rows);
                    page_l1 += page_bytes;
                    right_page_l1 += page_bytes;
                    w.advance();
                }
            }
            if constexpr (W_SHIFT) {
                G6_ZONE("G6_COL_REALIGN");
                using elem_t = std::conditional_t<page_bytes == 4096, uint32_t, uint16_t>;
                const uint32_t c = col_offset_in_tile;
                uint32_t page_l1 = block_l1;
                uint32_t right_page_l1 = right_l1;
                for (uint32_t p = 0; p < n; ++p) {
                    for (uint32_t j = 0; j < g6_slice::TILE_DIM; ++j) {
                        if (j + c < g6_slice::TILE_DIM) {
                            dataflow_kernel_lib::copy_tile_column<cb_slice_pages, elem_t>(page_l1, j + c, page_l1, j);
                        } else {
                            dataflow_kernel_lib::copy_tile_column<cb_slice_pages, elem_t>(
                                right_page_l1, j + c - g6_slice::TILE_DIM, page_l1, j);
                        }
                    }
                    page_l1 += page_bytes;
                    right_page_l1 += page_bytes;
                }
            }
        };

    const uint32_t num_blocks = (core_pages + block_pages - 1) / block_pages;
    // A ragged last block narrows only its NoC work; the handshake stays at block_pages.
    auto pages_of = [&](uint32_t block_idx) {
        const uint32_t left = core_pages - block_idx * block_pages;
        return left < block_pages ? left : block_pages;
    };
    // trid_overlap_rw (perf experiment): G6_GROUP = g pages per read transaction id (0 = auto: the fewest
    // pages that keep a block's groups within the 15 ids). The block is reserved and issued whole, every group
    // under its own id; groups retire in order (per-id barrier) and are pushed as soon as they land, so the
    // writer stores group k while groups k+1.. are still on the wire. More groups than ids: group k reuses
    // the id of group k - 15 after retiring it.
#ifdef G6_GROUP
    constexpr uint32_t group_cfg = G6_GROUP;
#else
    constexpr uint32_t group_cfg = 0xFFFFFFFFu;
#endif
    constexpr bool GROUPED =
        group_cfg != 0xFFFFFFFFu && read_trids == 0 && !(W_SHIFT || BLOCK_ROWS || STAGGER || COALESCE);
    constexpr uint32_t T_IDS = NOC_MAX_TRANSACTION_ID;
    constexpr uint32_t group_pages_raw =
        group_cfg == 0 ? (block_pages + T_IDS - 1) / T_IDS : (group_cfg < block_pages ? group_cfg : block_pages);
    constexpr uint32_t group_pages = group_pages_raw == 0 ? 1 : group_pages_raw;
    static_assert(!GROUPED || group_pages * g6_slice::MAX_RUNS <= NOC_MAX_TRANSACTION_ID_COUNT);
    if constexpr (GROUPED) {
        const Noc noc;
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t n = pages_of(block_idx);
            const uint32_t groups = (n + group_pages - 1) / group_pages;
            {
                G6_ZONE("G6_CB_RESERVE");
                cb_reserve_back(cb_slice_pages, block_pages);
            }
            const uint32_t block_l1 = get_write_ptr(cb_slice_pages);
            uint32_t pushed = 0;
            auto retire = [&](uint32_t g) {
                {
                    G6_ZONE("G6_READ_BARRIER");
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, (g % T_IDS) + 1);
                }
                const uint32_t p0 = g * group_pages;
                const uint32_t left = n - p0;
                finish_block(block_l1 + p0 * page_bytes, 0, left < group_pages ? left : group_pages);
                const uint32_t cnt = g + 1 == groups ? block_pages - pushed : group_pages;
                cb_push_back(cb_slice_pages, cnt);
                pushed += cnt;
            };
            for (uint32_t g = 0; g < groups; ++g) {
                if (g >= T_IDS) {
                    retire(g - T_IDS);
                }
                dataflow_kernel_lib::set_read_trid(noc, (g % T_IDS) + 1);
                G6_ZONE("G6_FETCH_ISSUE");
                const uint32_t p0 = g * group_pages;
                const uint32_t p1 = p0 + group_pages < n ? p0 + group_pages : n;
                fetch_pages(walk, p0, p1, block_l1, 0);
            }
            for (uint32_t g = groups > T_IDS ? groups - T_IDS : 0; g < groups; ++g) {
                retire(g);
            }
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);
    } else if constexpr (read_trids == 0) {
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            const uint32_t pages_this_block = pages_of(block_idx);
            {
                G6_ZONE("G6_CB_RESERVE");
                cb_reserve_back(cb_slice_pages, block_pages);
            }
            const uint32_t block_l1 = get_write_ptr(cb_slice_pages);
            [[maybe_unused]] const uint32_t right_l1 = W_SHIFT || BLOCK_ROWS ? get_write_ptr(cb_right_col_tile) : 0;
            if constexpr (BLOCK_ROWS) {
                block_head = walk;
            }
            fetch_block(block_l1, right_l1, pages_this_block);
            {
                G6_ZONE("G6_READ_BARRIER");
                noc_async_read_barrier();
            }
            // Runs after the barrier, which invalidates the L1 cache for these loads.
            finish_block(block_l1, right_l1, pages_this_block);
            cb_push_back(cb_slice_pages, block_pages);
        }
    } else {
        // trid ring: block k carries id (k % T) + 1, the same id as block k - T, so the id about to be
        // reused is exactly the oldest block's: one per-id wait retires it and frees the id.
        // kernel_main is not a template: the discarded branch still compiles, so the ring size never is 0.
        constexpr uint32_t ring = read_trids != 0 ? read_trids : 1;
        const Noc noc;
        constexpr uint32_t block_bytes = block_pages * page_bytes;
        constexpr uint32_t cb_bytes = cb_depth * block_bytes;
        const uint32_t cb_base = get_write_ptr(cb_slice_pages);  // no push yet: start of the CB region
        const uint32_t cb_end = cb_base + cb_bytes;
        // Retire the oldest outstanding block (at the CB write pointer, which lags the in-flight blocks).
        auto retire = [&](uint32_t block_idx) {
            {
                G6_ZONE("G6_READ_BARRIER");
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, (block_idx % ring) + 1);
            }
            finish_block(get_write_ptr(cb_slice_pages), 0, pages_of(block_idx));
            cb_push_back(cb_slice_pages, block_pages);
        };
        for (uint32_t block_idx = 0; block_idx < num_blocks; ++block_idx) {
            if (block_idx >= ring) {
                retire(block_idx - ring);
            }
            const uint32_t in_flight = block_idx < ring ? block_idx : ring - 1;
            {
                G6_ZONE("G6_CB_RESERVE");
                cb_reserve_back(cb_slice_pages, (in_flight + 1) * block_pages);
            }
            uint32_t block_l1 = get_write_ptr(cb_slice_pages) + in_flight * block_bytes;
            block_l1 = block_l1 >= cb_end ? block_l1 - cb_bytes : block_l1;
            dataflow_kernel_lib::set_read_trid(noc, (block_idx % ring) + 1);  // tags the reads below
            fetch_block(block_l1, 0, pages_of(block_idx));
        }
        const uint32_t to_drain = num_blocks < ring ? num_blocks : ring;
        for (uint32_t d = num_blocks - to_drain; d < num_blocks; ++d) {
            retire(d);
        }
        dataflow_kernel_lib::set_read_trid(noc, 0);  // restore untagged, as the firmware expects
    }
}
