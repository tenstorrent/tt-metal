// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_softmax reader (NCRISC / NoC0). The regime is compile-time (regime_id against the host's REGIME_ID table).
//
// last_resident — block operation `load_row_block`: per block, ONE reserve of the whole
// [block_extent x block_row_tiles] tile block on cb_input_tiles, then (R7, read_rows_as_batches) its reads in batches
// of read_batch_tiles within a row, each batch under its own NoC transaction id with read_window_batches batches in
// flight, each pushed as soon as its own reads land — the compute's max folds a batch while the next ones are still on
// the NoC. cb_input_tiles holds x_depth blocks (R7: 2 where a core runs several and they fit), so block b+1 loads
// while block b computes.
//
// last_split_row / last_streaming — this core owns the segment [seg_start, seg_start + seg_tiles) of each of its
// tile rows: a resident segment is one block, read like a last_resident block (R7: batched pushes); a streamed one
// is read in chunks of block_row_tiles (one reserve, all reads, one barrier, one push per chunk). A streamed chunk is
// reserved / pushed at its NOMINAL size block_row_tiles even when the segment's last chunk is short (the compute waits
// / pops the same count and reads only the valid tiles), so every chunk sits at the same ring offset (catalog
// tensix_all_reduce: uniform quantum over a ragged split).
//   resident:  read the segment                      -> exchange (G > 1)
//   streamed:  read the segment (online stats pass)  -> exchange (G > 1) -> read it again (emit pass)
// Exchange (G > 1), this kernel's half:
//   root (member G - 1): wait for the group's gather increments (gather_count: one per piece; every core's writer,
//     its own included, has written its pieces' (m_j, s_j) into cb_gather_max / cb_gather_sum), push both to
//     compute; wait for compute's combined (M, normalizer) tiles in cb_stats_global_out and multicast them WHOLE to
//     the group's landing buffer (ttnn.Mcast sender pipe; its loopback fills the root's own landing too — R6: no RISC
//     compaction on the root's critical path).
//   member: receive the multicast landing tiles (receiver pipe).
//   everyone: expand row `landing_row` of the landing tiles (one-row split: row 0; ragged: the piece's row in its
//     group) into a col-0-valid cb_global_max / cb_global_norm tile, once per piece.
// R6 ragged split (named CT arg split_rows_per_group > 1): a core may hold a second piece — the head of the next tile
// row — read into its own CB (cb_input_tail) right after the first, before the exchange.
//   everyone: expand the landing buffer into col-0-valid cb_global_max / cb_global_norm tiles for compute.
// The root also writes the pad rows of its last gather tile (rows G..32*gather_tiles - 1: max -FLT_MAX, sum 0), so
// the combine's column reductions see only real members. Those rows are never written by a member (no race); the
// fill runs while its first chunk's DRAM reads are in flight. The scaler tile is generated once, before any block.
//
// Column family (R4: second_last_* / outer_*) — block operation `load_line_block`: this core owns lines
// [start_line, start_line + core_lines) (a line = a (col_batch, tile_col) tile column or a (pre, inner_tile) tile
// position), walked in blocks of block_lines (block_tile_rows) lines. A block is read in chunks of block_row_tiles
// elements along the row (resident: the whole line, row_tiles; streamed: one stream chunk, and the block read twice):
// per chunk ONE reserve, the pages issued in DRAM page order — element-major, the block's lines contiguous — into a
// row-major [element][line] layout (slot e * extent + j), ONE barrier, ONE push. Line u's element t is page
// (u / lines_per_batch) * batch_page_stride + u % lines_per_batch + t * elem_page_stride, so a block may cross a
// batch. A streamed chunk is reserved / pushed at its NOMINAL size block_row_tiles * block_lines (uniform quantum:
// every chunk sits at the same ring offset even in a ragged block or a short tail chunk); a resident block at its
// actual size (the ragged block is the core's last). second_last prepares the scaler for REDUCE_COL (its bfloat16 MAX
// reads it on the FPU path); every other regime for REDUCE_ROW.
//
// CT args: cb_input_tiles, cb_reduce_scaler, row_tiles, block_row_tiles, block_tile_rows, group_size,
//          gather_tiles, sem_gather, regime_id + the REGIME_ID table (3), the exchange CB ids (12),
//          TensorAccessorArgs(x), then the multicast channel's args (named offsets "mcast_ct_offset/_rt_offset").
// RT args: start_tile_row, core_tile_rows, seg_start, seg_tiles, is_root, gather_count, landing_row,
//          tail_tile_row, tail_seg_start, tail_tiles (0: no second piece), tail_landing_row, then the multicast
//          channel's.
//          Column family: start_line, core_lines, lines_per_batch, elem_page_stride, batch_page_stride.
// Named CT args: the column family's REGIME_ID entries (regime_<name>); pad_rows / pad_cols (H / W not a multiple of
// 32); R7's read_batch_tiles / read_window_batches / read_nocs (the resident read stream). Common RT args: the image's
// tile padding (ht, wt, h_last, w_last: the host's TilePadding), then x_addr.
//
// Non-aligned x (R5; aten_softmax_padding.hpp): after a chunk's (R7: a read batch's) barrier and before its push, the
// padding that lies along dim in a partial tile is overwritten with -inf in the valid lines — dim last: columns >=
// w_last of the valid rows of each tile row's last tile; second_last: rows >= h_last of the valid columns of each
// line's last element; outer: none (no padding lies along an outer dim). Only the stats pass's read is masked (a
// streamed emit pass computes the padding lanes as garbage, which the writer zeroes). Aligned shapes compile the
// masking out.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_padding.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_tile_layout.hpp"

namespace {
constexpr uint32_t NEG_FLT_MAX_BITS = 0xFF7FFFFFu;  // -FLT_MAX: a gather pad row's max (never the group max)
constexpr uint32_t EXCHANGE_STATS = 2;              // (M, normalizer): the combined tiles multicast back to the group
// R7: a resident block / segment is read in batches, each under its own NoC transaction id (ids 1..window; 0 is
// untagged), so a landed batch is pushed while the later ones are still in flight.
constexpr uint32_t FIRST_BATCH_TRID = 1;
}  // namespace

void kernel_main() {
    namespace ct = aten_softmax::reader_ct;
    constexpr uint32_t cb_input_tiles = get_compile_time_arg_val(ct::CB_INPUT_TILES);
    constexpr uint32_t cb_reduce_scaler = get_compile_time_arg_val(ct::CB_REDUCE_SCALER);
    constexpr uint32_t row_tiles = get_compile_time_arg_val(ct::ROW_TILES);
    constexpr uint32_t block_row_tiles = get_compile_time_arg_val(ct::BLOCK_ROW_TILES);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(ct::BLOCK_TILE_ROWS);
    constexpr uint32_t group_size = get_compile_time_arg_val(ct::GROUP_SIZE);
    constexpr uint32_t gather_tiles = get_compile_time_arg_val(ct::GATHER_TILES);
    constexpr uint32_t sem_gather = get_compile_time_arg_val(ct::SEM_GATHER);
    constexpr uint32_t regime_id = get_compile_time_arg_val(ct::REGIME_ID);
    constexpr uint32_t regime_resident = get_compile_time_arg_val(ct::REGIME_RESIDENT);
    constexpr uint32_t regime_split_row = get_compile_time_arg_val(ct::REGIME_SPLIT_ROW);
    constexpr uint32_t regime_streaming = get_compile_time_arg_val(ct::REGIME_STREAMING);
    // Exchange CB ids (EXCHANGE_CB_IDS order): lane_max, lane_sum, stats_local (compute / writer only), then the
    // reader's.
    constexpr uint32_t xcb = ct::EXCHANGE_CBS;
    namespace xs = aten_softmax::exchange_cb;
    constexpr uint32_t cb_gather_max = get_compile_time_arg_val(xcb + xs::GATHER_MAX);
    constexpr uint32_t cb_gather_sum = get_compile_time_arg_val(xcb + xs::GATHER_SUM);
    constexpr uint32_t cb_stats_global_out = get_compile_time_arg_val(xcb + xs::STATS_GLOBAL_OUT);
    constexpr uint32_t cb_global_max = get_compile_time_arg_val(xcb + xs::GLOBAL_MAX);
    constexpr uint32_t cb_global_norm = get_compile_time_arg_val(xcb + xs::GLOBAL_NORM);
    constexpr uint32_t cb_stats_landing = get_compile_time_arg_val(xcb + xs::STATS_LANDING);
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto mc = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("mcast_ct_offset"),
        get_named_compile_time_arg_val("mcast_rt_offset")>();
    constexpr uint32_t regime_sl_resident = get_named_compile_time_arg_val("regime_second_last_resident");
    constexpr uint32_t regime_sl_streaming = get_named_compile_time_arg_val("regime_second_last_streaming");
    constexpr uint32_t regime_outer_resident = get_named_compile_time_arg_val("regime_outer_resident");
    constexpr uint32_t regime_outer_streaming = get_named_compile_time_arg_val("regime_outer_streaming");
    constexpr bool second_last = regime_id == regime_sl_resident || regime_id == regime_sl_streaming;
    constexpr bool columns = second_last || regime_id == regime_outer_resident || regime_id == regime_outer_streaming;
    static_assert(
        regime_id == regime_resident || regime_id == regime_split_row || regime_id == regime_streaming || columns,
        "aten_softmax reader: regime_id is not in the host's REGIME_ID table");

    // Slots 0..1 agree between reader_rt and reader_col_rt (START_TILE_ROW / START_LINE, CORE_*).
    namespace rt = aten_softmax::reader_rt;
    namespace col_rt = aten_softmax::reader_col_rt;
    const uint32_t x_addr = get_common_arg_val<uint32_t>(aten_softmax::reader_common::X_ADDR);
    const uint32_t start_tile_row = get_arg_val<uint32_t>(rt::START_TILE_ROW);
    const uint32_t core_tile_rows = get_arg_val<uint32_t>(rt::CORE_TILE_ROWS);

    constexpr uint32_t x_page_bytes = get_tile_size(cb_input_tiles);
    const auto x_accessor = TensorAccessor(x_args, x_addr, x_page_bytes);
    constexpr uint32_t x_elem_bytes = x_page_bytes / aten_softmax::TILE_WORDS;
    constexpr uint32_t x_stats_tile_bytes = aten_softmax::TILE_WORDS * sizeof(uint32_t);  // a float32 stats tile
    using Pad = aten_softmax::
        TilePadding<get_named_compile_time_arg_val("pad_rows") != 0, get_named_compile_time_arg_val("pad_cols") != 0>;
    const Pad pad = Pad::from_common_args(aten_softmax::reader_common::HT);
    Noc noc;

    // Perf 1 (row_padded_reads) — every tile of x is read through read_tile(): a tile whose rows >= valid_rows are
    // padding (the last tile row of an image when H % 32 != 0; every tile row of a decode-shaped x, H = 1) is read
    // only through its valid rows, not as the whole page. Rows are independent through every max / exp / sum / emit
    // (lane-wise folds, REDUCE_ROW finalizes, REDUCE_COL combines across members), the padding along dim is
    // overwritten with -inf by the masks below, and the writer zeroes every output padding row, so the unread rows
    // are don't-care (the golden inputs already fill them with NaN). A tile's valid rows are two byte runs of its
    // page (tile = 4 row-major 16x16 faces; rows 0..15 in faces 0 / 1, rows 16..31 in faces 2 / 3):
    //   valid_rows <= 16: [0, h * face_row) of face 0 and [face, face + h * face_row) of face 1;
    //   valid_rows  > 16: [0, 2 * face + (h - 16) * face_row) and [3 * face, 3 * face + (h - 16) * face_row).
    // Both start on a face boundary (DRAM-read aligned: 64 B on Blackhole), every length is a multiple of a face row
    // (32 / 64 B). The two runs become ONE read of the prefix when the gap between them is <= READ_GAP_MERGE_BYTES:
    // tiny DRAM reads are request-bound (~548 M requests / s chip-wide), so a second request costs more than a short
    // gap; a long gap costs more bytes than the request. Measured (perf_experiments/row_padded_reads, DM-only path,
    // (1,16,1,32768), Blackhole): float32 h = 1 two runs 241.8 us vs prefix 265.5 (gap 960 B); bfloat16 the prefix
    // (gap <= 480 B at every h) wins and two 32 B runs regress at h = 31 (239.7 vs 227.5 us); full page 449.2 /
    // 225.9 us. Raw NoC: noc_async_read_page moves only whole pages, so the runs go through
    // noc_async_read_one_packet on the page's NoC address (TensorAccessor::get_noc_addr); a transaction id set by
    // noc_async_read_set_trid tags them the same way.
    constexpr uint32_t x_face_row_bytes = aten_softmax::FACE_DIM * x_elem_bytes;
    constexpr uint32_t x_face_bytes = aten_softmax::FACE_DIM * x_face_row_bytes;
    constexpr uint32_t READ_GAP_MERGE_BYTES = 480;
    struct TileRuns {
        uint32_t run0, off1, run1;
        bool partial, merged;
    };
    auto tile_runs = [](uint32_t valid_rows) -> TileRuns {
        if (!Pad::rows_padded || valid_rows >= aten_softmax::TILE_DIM) {
            return {0, 0, 0, false, false};
        }
        const bool top = valid_rows <= aten_softmax::FACE_DIM;
        const uint32_t tail_rows = top ? valid_rows : valid_rows - aten_softmax::FACE_DIM;
        const uint32_t run0 = top ? tail_rows * x_face_row_bytes : 2 * x_face_bytes + tail_rows * x_face_row_bytes;
        const uint32_t off1 = top ? x_face_bytes : 3 * x_face_bytes;
        return {run0, off1, tail_rows * x_face_row_bytes, true, off1 - run0 <= READ_GAP_MERGE_BYTES};
    };
    auto read_tile = [&](uint32_t page, uint32_t l1_addr, const TileRuns& runs, uint8_t read_noc) {
        if constexpr (Pad::rows_padded) {
            if (runs.partial) {
                const uint64_t src = x_accessor.get_noc_addr(page, 0, read_noc);
                if (runs.merged) {
                    noc_async_read_one_packet(src, l1_addr, runs.off1 + runs.run1, read_noc);
                } else {
                    noc_async_read_one_packet(src, l1_addr, runs.run0, read_noc);
                    noc_async_read_one_packet(src + runs.off1, l1_addr + runs.off1, runs.run1, read_noc);
                }
                return;
            }
        }
        noc_async_read_page(page, x_accessor, l1_addr, 0, read_noc);
    };

    // R7 — load a resident block / segment as it will be consumed: `rows` rows of `tiles` tiles (row r's tile t is
    // page row_first_page(r) + t, CB slot r * tiles + t) in batches of read_batch_tiles within a row. Each batch's
    // reads carry their own transaction id; at most read_window_batches batches are in flight, and each is pushed as
    // soon as ITS reads land (a trid-scoped barrier, never a drain-everything one), so the compute folds batch k while
    // batch k + 1.. are still on the NoC. ONE reserve of the whole block up front (its slots are contiguous). Before a
    // batch is pushed, mask(r, t0, n, addr) may rewrite its landed tiles (the -inf padding along dim). after_issue()
    // runs once, after the first window is issued (RISC work overlapped with the reads in flight).
    // read_nocs == 2: batch i is read on NoC (i & 1), so the responses return over both NoCs — a core's place in the
    // grid then decides less of when its data lands (measured: the grid's last first-block arrival moves earlier).
    // Only when the writer issues no NoC reads (the host passes 2 only without output padding): the per-NoC read
    // counters (NIU_MST_RD_RESP_RECEIVED) are shared by both RISCs, so the writer's drain-all read barrier on NoC 1
    // would count this kernel's reads. This kernel waits on its own reads by transaction id only.
    constexpr uint32_t read_batch_tiles = get_named_compile_time_arg_val("read_batch_tiles");
    constexpr uint32_t read_window_batches = get_named_compile_time_arg_val("read_window_batches");
    constexpr uint32_t read_nocs = get_named_compile_time_arg_val("read_nocs");
    static_assert(read_window_batches >= 1 && FIRST_BATCH_TRID + read_window_batches - 1 <= NOC_MAX_TRANSACTION_ID);
    static_assert(
        read_nocs == 1 || (read_nocs == 2 && !Pad::any), "aten_softmax reader: dual-NoC reads need no padding");
    // Perf 1: last_resident alternates NoCs only for a core's FIRST block (dual_reads), whose arrival R7's lever evens
    // out; from block 1 on the writer is draining the previous block on NoC 1, so the reads stay on NoC 0.
    bool dual_reads = true;
    auto batch_noc = [&](uint32_t batch) -> uint8_t { return read_nocs == 2 && dual_reads ? (batch & 1) : noc_index; };
    auto read_rows_as_batches = [&](uint32_t cb_x,
                                    uint32_t rows,
                                    uint32_t tiles,
                                    auto row_first_page,
                                    auto row_valid_rows,
                                    auto mask,
                                    auto after_issue) {
        // Stage zones (perf_instrumentation.hpp; permanent): reader_reserve = back-pressure from compute (the
        // block's slots still hold the previous block); per batch, reader_issue = RISC issue cost, reader_land =
        // waiting for that batch's reads to land.
        MaybeDeviceZoneScope("reader_read");
        {
            MaybeDeviceZoneScope("reader_reserve");
            cb_reserve_back(cb_x, rows * tiles);
        }
        const uint32_t base = get_write_ptr(cb_x);
        const uint32_t total = rows * ((tiles + read_batch_tiles - 1) / read_batch_tiles);
        uint32_t issued = 0, issue_r = 0, issue_t0 = 0;
        uint32_t landed = 0, land_r = 0, land_t0 = 0;
        while (landed < total) {
            {
                MaybeDeviceZoneScope("reader_issue");
                while (issued < total && issued - landed < read_window_batches) {
                    const uint32_t n = (tiles - issue_t0) < read_batch_tiles ? (tiles - issue_t0) : read_batch_tiles;
                    const uint8_t issue_noc = batch_noc(issued);
                    noc_async_read_set_trid(FIRST_BATCH_TRID + issued % read_window_batches, issue_noc);
                    const uint32_t first_page = row_first_page(issue_r) + issue_t0;
                    const TileRuns runs = tile_runs(row_valid_rows(issue_r));
                    uint32_t l1_write_addr = base + (issue_r * tiles + issue_t0) * x_page_bytes;
                    for (uint32_t i = 0; i < n; ++i) {
                        read_tile(first_page + i, l1_write_addr, runs, issue_noc);
                        l1_write_addr += x_page_bytes;
                    }
                    ++issued;
                    issue_t0 += n;
                    if (issue_t0 == tiles) {
                        issue_t0 = 0;
                        ++issue_r;
                    }
                }
            }
            if (landed == 0) {
                after_issue();
            }
            const uint32_t n = (tiles - land_t0) < read_batch_tiles ? (tiles - land_t0) : read_batch_tiles;
            {
                MaybeDeviceZoneScope("reader_land");
                // The trid-scoped barrier polls the NIU's per-id OUTSTANDING count, which counts a request only
                // once the read command buffer has sent it: a batch issued just before its own barrier (a one-
                // batch block) can still sit in the command buffer, read as 0 outstanding, and be pushed before
                // it lands. Wait for the command buffer to drain first (measured: bfloat16 single-tile blocks
                // read stale L1 without it).
                const uint8_t land_noc = batch_noc(landed);
                while (!noc_cmd_buf_ready(land_noc, read_cmd_buf)) {
                }
                noc_async_read_barrier_with_trid(FIRST_BATCH_TRID + landed % read_window_batches, land_noc);
            }
            mask(land_r, land_t0, n, base + (land_r * tiles + land_t0) * x_page_bytes);
            cb_push_back(cb_x, n);
            ++landed;
            land_t0 += n;
            if (land_t0 == tiles) {
                land_t0 = 0;
                ++land_r;
            }
        }
        for (uint32_t b = 0; b < read_nocs; ++b) {
            noc_async_read_set_trid(0, batch_noc(b));  // untagged again
        }
    };

    // Reduce scaler (1.0): only the bfloat16 FPU MAX path reads its values; the float32 SFPU path only waits on it.
    // second_last's MAX reduces down columns (REDUCE_COL); every other regime's along rows.
    constexpr auto scaler_reduce_dim = second_last ? ckernel::ReduceDim::REDUCE_COL : ckernel::ReduceDim::REDUCE_ROW;
    dataflow_kernel_lib::
        calculate_and_prepare_reduce_scaler<cb_reduce_scaler, ckernel::PoolType::MAX, scaler_reduce_dim>();

    if constexpr (columns) {
        constexpr bool col_streamed = regime_id == regime_sl_streaming || regime_id == regime_outer_streaming;
        constexpr uint32_t passes = col_streamed ? 2 : 1;  // streamed: online stats pass, then the emit pass
        const uint32_t lines_per_batch = get_arg_val<uint32_t>(col_rt::LINES_PER_BATCH);
        const uint32_t elem_page_stride = get_arg_val<uint32_t>(col_rt::ELEM_PAGE_STRIDE);
        const uint32_t batch_page_stride = get_arg_val<uint32_t>(col_rt::BATCH_PAGE_STRIDE);
        for (uint32_t block_line = 0; block_line < core_tile_rows; block_line += block_tile_rows) {
            // The ragged block (extent < block_tile_rows) is always this core's last.
            const uint32_t extent =
                (core_tile_rows - block_line) < block_tile_rows ? (core_tile_rows - block_line) : block_tile_rows;
            const uint32_t first_line = start_tile_row + block_line;
            const uint32_t first_batch_page = (first_line / lines_per_batch) * batch_page_stride;
            const uint32_t first_in_batch = first_line % lines_per_batch;
            for (uint32_t pass = 0; pass < passes; ++pass) {
                for (uint32_t e0 = 0; e0 < row_tiles; e0 += block_row_tiles) {
                    const uint32_t valid = (row_tiles - e0) < block_row_tiles ? (row_tiles - e0) : block_row_tiles;
                    const uint32_t quantum = col_streamed ? block_row_tiles * block_tile_rows : valid * extent;
                    MaybeDeviceZoneScope("reader_read");  // the chunk: reserve (back-pressure), issue, barrier
                    cb_reserve_back(cb_input_tiles, quantum);
                    uint32_t l1_write_addr = get_write_ptr(cb_input_tiles);
                    for (uint32_t e = e0; e < e0 + valid; ++e) {
                        uint32_t batch_page = first_batch_page + e * elem_page_stride;
                        uint32_t in_batch = first_in_batch;
                        // second_last: element e is image tile row e (its padding rows lie along dim; the -inf mask
                        // below overwrites them in the valid columns, the rest are don't-care).
                        const TileRuns elem_runs = tile_runs(second_last ? pad.rows(e) : aten_softmax::TILE_DIM);
                        for (uint32_t j = 0; j < extent; ++j) {
                            if constexpr (second_last) {
                                read_tile(batch_page + in_batch, l1_write_addr, elem_runs, noc_index);
                            } else {
                                // outer: a line is one tile position of the [.., Ht, Wt] inner tiles; in the image's
                                // last tile row its padding rows are off dim (don't-care).
                                const uint32_t pos = in_batch % (pad.image_tile_rows * pad.image_tile_cols);
                                read_tile(
                                    batch_page + in_batch,
                                    l1_write_addr,
                                    tile_runs(pad.rows(pos / pad.image_tile_cols)),
                                    noc_index);
                            }
                            l1_write_addr += x_page_bytes;
                            if (++in_batch == lines_per_batch) {
                                in_batch = 0;
                                batch_page += batch_page_stride;
                            }
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (second_last && Pad::rows_padded) {
                        // The line's last element (image tile row ht_count - 1): rows >= h_last of the valid columns.
                        if (pass == 0 && e0 + valid == row_tiles) {
                            uint32_t tile_addr = get_write_ptr(cb_input_tiles) + (valid - 1) * extent * x_page_bytes;
                            uint32_t wt = first_in_batch;  // second_last: a line's tile column (lines_per_batch = Wt)
                            for (uint32_t j = 0; j < extent; ++j) {
                                aten_softmax::mask_col_tile<x_elem_bytes>(
                                    tile_addr, pad.rows(row_tiles - 1), pad.cols(wt));
                                tile_addr += x_page_bytes;
                                if (++wt == lines_per_batch) {
                                    wt = 0;
                                }
                            }
                        }
                    }
                    cb_push_back(cb_input_tiles, quantum);
                }
            }
        }
    } else if constexpr (regime_id == regime_resident) {
        for (uint32_t block_row = 0; block_row < core_tile_rows; block_row += block_tile_rows) {
            // The ragged block (block_extent < block_tile_rows) is always this core's last.
            const uint32_t block_extent =
                (core_tile_rows - block_row) < block_tile_rows ? (core_tile_rows - block_row) : block_tile_rows;
            const uint32_t first_row = start_tile_row + block_row;
            dual_reads = block_row == 0;
            read_rows_as_batches(
                cb_input_tiles,
                block_extent,
                block_row_tiles,
                [&](uint32_t r) { return (first_row + r) * row_tiles; },
                [&](uint32_t r) { return pad.rows((first_row + r) % pad.image_tile_rows); },
                [&](uint32_t r, uint32_t t0, uint32_t n, uint32_t addr) {
                    if constexpr (Pad::cols_padded) {
                        // Each tile row's last tile: columns >= w_last of its valid rows (masked in its batch, while
                        // the later batches are still in flight).
                        if (t0 + n == block_row_tiles) {
                            const uint32_t ht = (first_row + r) % pad.image_tile_rows;
                            aten_softmax::mask_row_tile<x_elem_bytes>(
                                addr + (n - 1) * x_page_bytes, pad.rows(ht), pad.cols(row_tiles - 1));
                        }
                    }
                },
                [] {});
        }
    } else {
        constexpr bool streamed = regime_id == regime_streaming;
        constexpr bool exchange = group_size > 1;
        // Ragged split (R6): a group owns split_rows_per_group > 1 tile rows; a core may hold a second piece (the head
        // of the next row), read into its own CB.
        constexpr bool ragged = get_named_compile_time_arg_val("split_rows_per_group") > 1;
        constexpr uint32_t cb_input_tail = get_named_compile_time_arg_val("cb_input_tail");
        const uint32_t seg_start = get_arg_val<uint32_t>(rt::SEG_START);
        const uint32_t seg_tiles = get_arg_val<uint32_t>(rt::SEG_TILES);
        const bool is_root = get_arg_val<uint32_t>(rt::IS_ROOT) != 0;
        // root: one gather increment per piece of the group
        const uint32_t gather_count = get_arg_val<uint32_t>(rt::GATHER_COUNT);
        const uint32_t landing_row = get_arg_val<uint32_t>(rt::LANDING_ROW);
        const uint32_t tail_tile_row = get_arg_val<uint32_t>(rt::TAIL_TILE_ROW);
        const uint32_t tail_seg_start = get_arg_val<uint32_t>(rt::TAIL_SEG_START);
        const uint32_t tail_tiles = get_arg_val<uint32_t>(rt::TAIL_TILES);  // 0: no second piece
        const uint32_t tail_landing_row = get_arg_val<uint32_t>(rt::TAIL_LANDING_ROW);

        // Gather pad rows of a one-row split (root only; see the file header). Written once: the gather tiles are
        // filled once. (A ragged split's pads are written by each row's last piece, writer side.)
        auto fill_gather_pads = [&]() {
            constexpr uint32_t first_pad = group_size - (gather_tiles - 1) * aten_softmax::TILE_DIM;
            if constexpr (exchange && !ragged && first_pad < aten_softmax::TILE_DIM) {
                constexpr uint32_t last_tile_word_offset = (gather_tiles - 1) * aten_softmax::TILE_WORDS;
                volatile tt_l1_ptr uint32_t* gmax =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gather_max)) +
                    last_tile_word_offset;
                volatile tt_l1_ptr uint32_t* gsum =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_gather_sum)) +
                    last_tile_word_offset;
                for (uint32_t rr = first_pad; rr < aten_softmax::TILE_DIM; ++rr) {
                    for (uint32_t w = 0; w < aten_softmax::FACE_DIM; ++w) {
                        gmax[aten_softmax::row_lo_word(rr) + w] = NEG_FLT_MAX_BITS;
                        gmax[aten_softmax::row_hi_word(rr) + w] = NEG_FLT_MAX_BITS;
                        gsum[aten_softmax::row_lo_word(rr) + w] = 0;
                        gsum[aten_softmax::row_hi_word(rr) + w] = 0;
                    }
                }
            }
        };

        // One pass over a segment [seg0, seg0 + tiles) of tile row `tile_row` into cb_x, in chunks of
        // block_row_tiles. `mask`: this pass masks the row's last tile (the stats pass).
        auto read_segment =
            [&](uint32_t cb_x, uint32_t tile_row, uint32_t seg0, uint32_t tiles, bool fill_pads, bool mask) {
                const uint32_t row_first_page = tile_row * row_tiles + seg0;
                // The row's last tile, local to the segment (>= tiles: another core's).
                const uint32_t last_local = row_tiles - 1 - seg0;
                const uint32_t tile_valid_rows = pad.rows(tile_row % pad.image_tile_rows);
                const uint32_t valid_rows = mask ? tile_valid_rows : 0;
                const TileRuns runs = tile_runs(tile_valid_rows);
                if constexpr (!streamed) {
                    // Resident segment (R7): one block, arriving in batches the max folds as they land.
                    read_rows_as_batches(
                        cb_x,
                        1,
                        tiles,
                        [&](uint32_t) { return row_first_page; },
                        [&](uint32_t) { return tile_valid_rows; },
                        [&](uint32_t, uint32_t t0, uint32_t n, uint32_t addr) {
                            if constexpr (Pad::cols_padded) {
                                if (valid_rows != 0 && last_local >= t0 && last_local < t0 + n) {
                                    aten_softmax::mask_row_tile<x_elem_bytes>(
                                        addr + (last_local - t0) * x_page_bytes, valid_rows, pad.cols(row_tiles - 1));
                                }
                            }
                        },
                        [&] {
                            if (fill_pads) {
                                fill_gather_pads();
                            }
                        });
                    return;
                }
                for (uint32_t t0 = 0; t0 < tiles; t0 += block_row_tiles) {
                    const uint32_t valid = (tiles - t0) < block_row_tiles ? (tiles - t0) : block_row_tiles;
                    const uint32_t quantum = streamed ? block_row_tiles : valid;  // resident: one block per segment
                    MaybeDeviceZoneScope("reader_read");
                    {
                        MaybeDeviceZoneScope("reader_reserve");
                        cb_reserve_back(cb_x, quantum);
                    }
                    uint32_t l1_write_addr = get_write_ptr(cb_x);
                    {
                        MaybeDeviceZoneScope("reader_issue");
                        for (uint32_t t = 0; t < valid; ++t) {
                            read_tile(row_first_page + t0 + t, l1_write_addr, runs, noc_index);
                            l1_write_addr += x_page_bytes;
                        }
                    }
                    if (fill_pads && t0 == 0) {
                        fill_gather_pads();
                    }
                    {
                        MaybeDeviceZoneScope("reader_land");
                        noc_async_read_barrier();
                    }
                    if constexpr (Pad::cols_padded) {
                        if (valid_rows != 0 && last_local >= t0 && last_local < t0 + valid) {
                            aten_softmax::mask_row_tile<x_elem_bytes>(
                                get_write_ptr(cb_x) + (last_local - t0) * x_page_bytes,
                                valid_rows,
                                pad.cols(row_tiles - 1));
                        }
                    }
                    cb_push_back(cb_x, quantum);
                }
            };

        // Row `row` of the landing (M, normalizer) tiles -> column 0 of one cb_global_max / cb_global_norm tile each.
        auto expand_landing = [&](uint32_t row) {
            volatile tt_l1_ptr uint32_t* landing =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_stats_landing));
            cb_reserve_back(cb_global_max, 1);
            cb_reserve_back(cb_global_norm, 1);
            volatile tt_l1_ptr uint32_t* gmax =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_global_max));
            volatile tt_l1_ptr uint32_t* gnorm =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_global_norm));
            const uint32_t lo = aten_softmax::row_lo_word(row);
            const uint32_t hi = aten_softmax::row_hi_word(row);
            for (uint32_t c = 0; c < aten_softmax::FACE_DIM; ++c) {
                gmax[aten_softmax::col0_word(c)] = landing[lo + c];
                gmax[aten_softmax::col0_word(aten_softmax::FACE_DIM + c)] = landing[hi + c];
                gnorm[aten_softmax::col0_word(c)] = landing[aten_softmax::TILE_WORDS + lo + c];
                gnorm[aten_softmax::col0_word(aten_softmax::FACE_DIM + c)] = landing[aten_softmax::TILE_WORDS + hi + c];
            }
            cb_push_back(cb_global_max, 1);
            cb_push_back(cb_global_norm, 1);
        };

        // The exchange's reader half (see the file header). One exchange per program: an exchanging group owns one
        // tile row (one-row split) or rows_per_group rows (ragged), and each of its cores exactly one piece set.
        auto exchange_stats = [&]() {
            const uint32_t landing_addr = get_write_ptr(cb_stats_landing);
            if (is_root) {
                Semaphore<> gather(sem_gather);
                {
                    MaybeDeviceZoneScope("reader_gather_wait");  // the group's slowest member's stats
                    cb_reserve_back(cb_gather_max, gather_tiles);
                    cb_reserve_back(cb_gather_sum, gather_tiles);
                    if constexpr (ragged) {
                        gather.wait_min(gather_count);
                        cb_push_back(cb_gather_max, gather_tiles);
                        cb_push_back(cb_gather_sum, gather_tiles);
                    } else {
                        // Perf 2 (online combine): each gather tile as soon as its members' 6-bit count field is
                        // complete; the arrival order -> the landing buffer's first words (idle on the root until the
                        // multicast) for the compute.
                        static_assert(gather_tiles <= 5, "6-bit fields: at most 5 gather tiles (G <= 160)");
                        volatile tt_l1_ptr uint32_t* order =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landing_addr);
                        uint32_t done = 0;
                        for (uint32_t k = 0; k < gather_tiles;) {
                            const uint32_t v = gather.value();
                            for (uint32_t t = 0; t < gather_tiles; ++t) {
                                const uint32_t want = t + 1 < gather_tiles
                                                          ? aten_softmax::TILE_DIM
                                                          : group_size - aten_softmax::TILE_DIM * (gather_tiles - 1);
                                if (!((done >> t) & 1u) && ((v >> (6 * t)) & 63u) == want) {
                                    order[k++] = t;
                                    done |= 1u << t;
                                    cb_push_back(cb_gather_max, 1);
                                    cb_push_back(cb_gather_sum, 1);
                                }
                            }
                        }
                    }
                }

                // The combined (M, normalizer) tiles go out whole, straight from compute's CB (no RISC compaction):
                // the multicast's loopback also lands them in this core's own landing buffer.
                {
                    MaybeDeviceZoneScope("reader_combine_wait");  // the root compute's combine
                    cb_wait_front(cb_stats_global_out, EXCHANGE_STATS);
                }
                {
                    MaybeDeviceZoneScope("reader_mcast_send");
                    auto sender = mc.optional_sender(noc);
                    sender->send(get_read_ptr(cb_stats_global_out), landing_addr, EXCHANGE_STATS * x_stats_tile_bytes);
                }
                cb_pop_front(cb_stats_global_out, EXCHANGE_STATS);
            } else {
                MaybeDeviceZoneScope("reader_mcast_recv");  // the whole exchange, seen from a member
                auto receiver = mc.optional_receiver(noc);
                receiver->receive();
            }
            expand_landing(landing_row);
            if constexpr (ragged) {
                if (tail_tiles > 0) {
                    expand_landing(tail_landing_row);
                }
            }
        };

        for (uint32_t r = 0; r < core_tile_rows; ++r) {
            const uint32_t tile_row = start_tile_row + r;
            read_segment(cb_input_tiles, tile_row, seg_start, seg_tiles, exchange && is_root && r == 0, true);
            if constexpr (ragged) {
                if (tail_tiles > 0) {
                    read_segment(cb_input_tail, tail_tile_row, tail_seg_start, tail_tiles, false, true);
                }
            }
            if constexpr (exchange) {
                exchange_stats();
            }
            if constexpr (streamed) {
                read_segment(cb_input_tiles, tile_row, seg_start, seg_tiles, false, false);
            }
        }
    }
}
