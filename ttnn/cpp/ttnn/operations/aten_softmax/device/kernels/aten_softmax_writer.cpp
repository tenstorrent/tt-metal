// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_softmax writer (BRISC / NoC1). The regime is compile-time (regime_id against the host's REGIME_ID table).
//
// Block operation `store_row_block`: each tile row's run of output tiles — the whole row (last_resident) or this
// core's segment [seg_start, seg_start + seg_tiles) (long rows) — is drained in batches of out_batch_tiles: one
// wait_front, the batch's page writes issued back to back, one flush (the L1 slots are reusable once the writes have
// left L1), one pop_front. The last batch of a run is short when out_batch_tiles does not divide it (only on a core
// that owns a single run, so the ring offset never matters afterwards). One write barrier at the end.
//
// Long rows with G > 1, and R6's short-row split — the exchange's writer half, before the first output batch: per
// piece, wait for compute's (m_j, s_j) (cb_stats_local, col-0 valid), move each stat's 32 values into two 16-float
// face-row chunks (cb_stats_stage), NoC-write them as row `gather_row` of gather tile `gather_tile` of the root's
// cb_gather_max / cb_gather_sum (the CBs sit at the same L1 address on every core; one-row split: member j at
// (j // 32, j % 32); ragged: piece position p, row k) — a ragged row's last piece also pads the gather tiles after it
// at that row (-FLT_MAX / 0) — then, after one write barrier, bump the root's gather semaphore once per piece. The
// output runs follow, one per piece. Batches never straddle cb_output_tiles' ring end (out_ring_tiles): a split
// core's second run starts wherever the first ended.

// Column family (R4: second_last_* / outer_*) — block operation `store_line_block`: the emit produces, per chunk of
// block_row_tiles elements (resident: the whole line), each line's run of that chunk's tiles in line order; a run is
// drained like a row run (batches of out_batch_tiles, which divides every run), its pages at line_first_page +
// t * elem_page_stride (line u's first page as in the reader).
//
// CT args: cb_output_tiles, out_batch_tiles, row_tiles, block_row_tiles, block_tile_rows, group_size, gather_tiles,
//          sem_gather, regime_id + the REGIME_ID table (3), the exchange CB ids (12), then TensorAccessorArgs(out).
// RT args: start_tile_row, core_tile_rows, seg_start, seg_tiles, root_x, root_y (virtual), gather_tile,
//          gather_row, pad_tiles, then the second piece's tile_row, seg_start, seg_tiles (0: none), gather_tile,
//          gather_row, pad_tiles.
//          Column family: start_line, core_lines, lines_per_batch, elem_page_stride, batch_page_stride, -, -.
// Named CT args: the column family's REGIME_ID entries (regime_<name>); pad_rows / pad_cols (H / W not a multiple of
// 32). Common RT args: the image's tile padding (ht, wt, h_last, w_last: the host's TilePadding), then out_addr.
//
// Non-aligned output (R5; aten_softmax_padding.hpp): per batch, after the wait_front and before the page writes, each
// partial tile's padding (rows >= h_last of an image's last tile row; columns >= w_last of its last tile column) is
// zeroed in the CB slot (whole-face-row runs by one NoC loopback read each from cb_pad_zeros, a scratch tile zeroed
// once at start, then one read barrier; the narrow column runs by RISC stores). A run names each of its tiles' valid
// extent: dim last, a tile row's (fixed rows, the row's last tile short on columns); second_last, a line's (fixed
// columns, its last element short on rows); outer, both fixed per line. Aligned shapes compile it out.

// Perf 2 (zero_prewrite) — the output's zero padding written while the writer would otherwise sit idle. A tile with
// valid_rows h < 32 and all 32 columns valid ("row-padded": dim last with H % 32 != 0 — the decode / vocab H = 1
// shapes —, an outer line of a short image) has valid runs A = [0, a_len) and B = [b_off, b_off + b_len) (rows < h of
// faces 0 / 1, and of 2 / 3 when h > 16; the reader's read_tile runs). While the writer waits for compute's (m_j, s_j)
// before the exchange send, or for the core's FIRST output batch, it polls, and until the awaited pages are there
// issues the next row-padded tile's zero write — the WHOLE page, from the zeroed scratch tile cb_pad_zeros — in store
// order (a cursor over the same run sequence the drain walks). A drained tile the cursor already passed is written as
// its two valid runs only (no CB padding fill), after its zero write is acked (its transaction id; normally long
// done); the rest take the R5 path (fill + whole page). The cursor never runs behind the drain (a batch's tiles are
// classified, then the cursor skips past the batch), so no zero write reaches a page after its data. At most
// PREZERO_WINDOW pre-zero tiles are in flight (one NoC write transaction id each); output writes carry TRID_DATA (the
// per-batch flush waits for them only) and the exchange's stats writes TRID_STATS (the send barrier waits for them
// only). A plain noc_async_write after a *_with_trid write inherits the trid (the tag is sticky on write_cmd_buf), so
// every write of the pre-zero build is tagged and the tag is reset at the end; a trid barrier / flush first waits for
// the command buffer (the per-id NIU counters count a request only once it has been sent).
// Raw NoC (helper gap): noc_async_write_page / TensorAccessor write whole pages only, so the sub-page runs (and the
// transaction ids) go through noc_async_write_one_packet_with_trid on TensorAccessor::get_noc_addr(page) — the writer
// twin of the reader's read_tile. Measured: vocab (1,151936) f32 softmax 115.5 -> 76.1 us (perf_experiments/
// zero_prewrite). Host named CT arg `prezero` (aten_softmax_program_descriptor.py prezero_output): on wherever the
// output has row-padded tiles, except the measured regressions — last_streaming (its stats pass is read-request-bound
// and the zero writes starve it: decode 32k bf16 +40 %), multi-block last_resident (DRAM-bound throughout, +3.7 %) and
// second_last (the whole-page zero write re-writes h/32 of each page in a DRAM-bound cell, +8 % at h = 24).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/noc_semaphore.h"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_args.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_padding.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/aten_softmax_tile_layout.hpp"

namespace {
constexpr uint32_t NEG_FLT_MAX_BITS = 0xFF7FFFFFu;  // -FLT_MAX: a ragged gather pad slot's max (never the group max)
constexpr uint32_t TRID_DATA = 1;                   // output writes
constexpr uint32_t TRID_STATS = 2;                  // the exchange's stats writes
constexpr uint32_t PREZERO_WINDOW = 4;              // pre-zero tiles in flight per core (one transaction id each)
constexpr uint32_t TRID_ZERO0 = 3;                  // pre-zero writes: TRID_ZERO0 .. TRID_ZERO0 + PREZERO_WINDOW - 1
static_assert(TRID_ZERO0 + PREZERO_WINDOW - 1 <= NOC_MAX_TRANSACTION_ID);
}  // namespace

void kernel_main() {
    namespace ct = aten_softmax::writer_ct;
    constexpr uint32_t xcb = ct::EXCHANGE_CBS;  // the exchange CB ids, in EXCHANGE_CB_IDS order
    constexpr uint32_t cb_output_tiles = get_compile_time_arg_val(ct::CB_OUTPUT_TILES);
    constexpr uint32_t out_batch_tiles = get_compile_time_arg_val(ct::OUT_BATCH_TILES);
    constexpr uint32_t row_tiles = get_compile_time_arg_val(ct::ROW_TILES);
    constexpr uint32_t block_row_tiles = get_compile_time_arg_val(ct::BLOCK_ROW_TILES);
    constexpr uint32_t block_tile_rows = get_compile_time_arg_val(ct::BLOCK_TILE_ROWS);
    constexpr uint32_t group_size = get_compile_time_arg_val(ct::GROUP_SIZE);
    constexpr uint32_t sem_gather = get_compile_time_arg_val(ct::SEM_GATHER);
    constexpr uint32_t regime_id = get_compile_time_arg_val(ct::REGIME_ID);
    constexpr uint32_t regime_resident = get_compile_time_arg_val(ct::REGIME_RESIDENT);
    namespace xs = aten_softmax::exchange_cb;
    constexpr uint32_t cb_stats_local = get_compile_time_arg_val(xcb + xs::STATS_LOCAL);
    constexpr uint32_t cb_gather_max = get_compile_time_arg_val(xcb + xs::GATHER_MAX);
    constexpr uint32_t cb_gather_sum = get_compile_time_arg_val(xcb + xs::GATHER_SUM);
    constexpr uint32_t cb_stats_stage = get_compile_time_arg_val(xcb + xs::STATS_STAGE);
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    constexpr uint32_t regime_sl_resident = get_named_compile_time_arg_val("regime_second_last_resident");
    constexpr uint32_t regime_sl_streaming = get_named_compile_time_arg_val("regime_second_last_streaming");
    constexpr uint32_t regime_outer_resident = get_named_compile_time_arg_val("regime_outer_resident");
    constexpr uint32_t regime_outer_streaming = get_named_compile_time_arg_val("regime_outer_streaming");
    constexpr bool second_last = regime_id == regime_sl_resident || regime_id == regime_sl_streaming;
    constexpr bool columns = second_last || regime_id == regime_outer_resident || regime_id == regime_outer_streaming;
    constexpr bool exchange = regime_id != regime_resident && !columns && group_size > 1;
    constexpr bool ragged = get_named_compile_time_arg_val("split_rows_per_group") > 1;

    // Slots 0..1 agree between writer_rt and writer_col_rt (START_TILE_ROW / START_LINE, CORE_*).
    namespace rt = aten_softmax::writer_rt;
    namespace col_rt = aten_softmax::writer_col_rt;
    const uint32_t out_addr = get_common_arg_val<uint32_t>(aten_softmax::writer_common::OUT_ADDR);
    const uint32_t start_tile_row = get_arg_val<uint32_t>(rt::START_TILE_ROW);
    const uint32_t core_tile_rows = get_arg_val<uint32_t>(rt::CORE_TILE_ROWS);
    const uint32_t seg_start = get_arg_val<uint32_t>(rt::SEG_START);
    const uint32_t run_tiles = regime_id == regime_resident ? block_row_tiles : get_arg_val<uint32_t>(rt::SEG_TILES);

    constexpr uint32_t out_page_bytes = get_tile_size(cb_output_tiles);
    const auto out_accessor = TensorAccessor(out_args, out_addr, out_page_bytes);
    constexpr uint32_t out_elem_bytes = out_page_bytes / aten_softmax::TILE_WORDS;
    using Pad = aten_softmax::
        TilePadding<get_named_compile_time_arg_val("pad_rows") != 0, get_named_compile_time_arg_val("pad_cols") != 0>;
    const Pad pad = Pad::from_common_args(aten_softmax::writer_common::HT);
    // Perf 2: row-padded output tiles exist and the host's prezero_output keeps the pre-zero path (see the header).
    constexpr bool zp = Pad::rows_padded && get_named_compile_time_arg_val("prezero") != 0;
    Noc noc;
    const uint8_t wnoc = noc_index;
    constexpr uint32_t cb_pad_zeros = get_named_compile_time_arg_val("cb_pad_zeros");
    uint32_t pad_zeros_addr = 0;
    if constexpr (Pad::any) {
        pad_zeros_addr = get_write_ptr(cb_pad_zeros);
        noc.async_write_zeros(CoreLocalMem<uint32_t>(pad_zeros_addr), out_page_bytes);
        noc.write_zeros_l1_barrier();
    }

    // ---- the run sequence, in store order --------------------------------------------------------------------------
    struct RunExtent {
        uint32_t rows, cols, edge_t, edge_rows, edge_cols;
    };
    struct Run {
        uint32_t first_page, page_stride, tiles;
        RunExtent ext;
    };
    uint32_t lines_per_batch = 0, elem_page_stride = 0, batch_page_stride = 0;
    if constexpr (columns) {
        lines_per_batch = get_arg_val<uint32_t>(col_rt::LINES_PER_BATCH);
        elem_page_stride = get_arg_val<uint32_t>(col_rt::ELEM_PAGE_STRIDE);
        batch_page_stride = get_arg_val<uint32_t>(col_rt::BATCH_PAGE_STRIDE);
    }
    uint32_t tail_tile_row = 0, tail_seg_start = 0, tail_tiles = 0;
    if constexpr (exchange) {
        tail_tile_row = get_arg_val<uint32_t>(rt::TAIL_TILE_ROW);
        tail_seg_start = get_arg_val<uint32_t>(rt::TAIL_SEG_START);
        tail_tiles = get_arg_val<uint32_t>(rt::TAIL_TILES);
    }
    // One tile row piece's run [seg0, seg0 + tiles) of tile row `tile_row` (rows fixed; the row's last tile short on
    // columns).
    auto row_run = [&](uint32_t tile_row, uint32_t seg0, uint32_t tiles) -> Run {
        RunExtent ext{aten_softmax::TILE_DIM, aten_softmax::TILE_DIM, tiles, 0, 0};
        if constexpr (Pad::any) {
            const uint32_t rows = pad.rows(tile_row % pad.image_tile_rows);
            ext = {rows, aten_softmax::TILE_DIM, row_tiles - 1 - seg0, rows, pad.cols(row_tiles - 1)};
        }
        return {tile_row * row_tiles + seg0, 1, tiles, ext};
    };
    struct Gen {
        uint32_t k, block_line, e0, j, extent, valid, batch_page, in_batch;
        bool started;
    };
    auto next_run = [&](Gen& g, Run& out) __attribute__((noinline)) -> bool {
        if constexpr (columns) {
            while (true) {
                if (!g.started) {
                    if (g.block_line >= core_tile_rows) {
                        return false;
                    }
                    g.extent = (core_tile_rows - g.block_line) < block_tile_rows ? (core_tile_rows - g.block_line)
                                                                                 : block_tile_rows;
                    const uint32_t first_line = start_tile_row + g.block_line;
                    g.valid = (row_tiles - g.e0) < block_row_tiles ? (row_tiles - g.e0) : block_row_tiles;
                    g.batch_page = (first_line / lines_per_batch) * batch_page_stride + g.e0 * elem_page_stride;
                    g.in_batch = first_line % lines_per_batch;
                    g.j = 0;
                    g.started = true;
                }
                if (g.j < g.extent) {
                    RunExtent ext{aten_softmax::TILE_DIM, aten_softmax::TILE_DIM, g.valid, 0, 0};
                    if constexpr (Pad::any) {
                        if constexpr (second_last) {
                            const uint32_t cols = pad.cols(g.in_batch);
                            ext = {aten_softmax::TILE_DIM, cols, row_tiles - 1 - g.e0, pad.rows(row_tiles - 1), cols};
                        } else {
                            const uint32_t pos = g.in_batch % (pad.image_tile_rows * pad.image_tile_cols);
                            const uint32_t rows = pad.rows(pos / pad.image_tile_cols);
                            const uint32_t cols = pad.cols(pos % pad.image_tile_cols);
                            ext = {rows, cols, g.valid, rows, cols};
                        }
                    }
                    out = {g.batch_page + g.in_batch, elem_page_stride, g.valid, ext};
                    if (++g.in_batch == lines_per_batch) {
                        g.in_batch = 0;
                        g.batch_page += batch_page_stride;
                    }
                    ++g.j;
                    return true;
                }
                g.started = false;
                g.e0 += block_row_tiles;
                if (g.e0 >= row_tiles) {
                    g.e0 = 0;
                    g.block_line += block_tile_rows;
                }
            }
        } else if constexpr (exchange) {
            if (g.k == 0) {
                g.k = 1;
                out = row_run(start_tile_row, seg_start, run_tiles);
                return true;
            }
            if (ragged && g.k == 1 && tail_tiles > 0) {
                g.k = 2;
                out = row_run(tail_tile_row, tail_seg_start, tail_tiles);
                return true;
            }
            return false;
        } else {
            if (g.k >= core_tile_rows) {
                return false;
            }
            out = row_run(start_tile_row + g.k, seg_start, run_tiles);
            ++g.k;
            return true;
        }
    };
    auto tile_extent = [](const Run& r, uint32_t t, uint32_t& rows, uint32_t& cols) {
        const bool edge = t == r.ext.edge_t;
        rows = edge ? r.ext.edge_rows : r.ext.rows;
        cols = edge ? r.ext.edge_cols : r.ext.cols;
    };
    // A row-padded tile (h < 32 rows, all columns): its valid runs A = [0, a_len), B = [b_off, b_off + b_len).
    constexpr uint32_t face_row_bytes = aten_softmax::FACE_DIM * out_elem_bytes;
    constexpr uint32_t face_bytes = aten_softmax::FACE_DIM * face_row_bytes;
    struct ValidRuns {
        uint32_t a_len, b_off, b_len;
    };
    auto valid_runs = [](uint32_t h) -> ValidRuns {
        const bool top = h <= aten_softmax::FACE_DIM;
        const uint32_t tail = top ? h : h - aten_softmax::FACE_DIM;
        return {
            top ? tail * face_row_bytes : 2 * face_bytes + tail * face_row_bytes,
            top ? face_bytes : 3 * face_bytes,
            tail * face_row_bytes};
    };

    // ---- the pre-zero cursor ---------------------------------------------------------------------------------------
    Gen zgen{};
    Run zrun{};
    uint32_t zt = 0, zseq = 0;  // the cursor's tile: zrun's tile zt, store-order index zseq
    bool zhave = false, zdone = !zp;
    uint32_t
        zring[PREZERO_WINDOW];  // store-order index of each in-flight pre-zero tile, by issue count % PREZERO_WINDOW
    uint32_t zi = 0, za = 0;    // pre-zero tiles issued / known acked (in issue order)
    auto cmd_buf_idle = [&]() { return noc_cmd_buf_ready(wnoc, write_cmd_buf); };
    // Every write of this kernel's pre-zero path: one packet (<= a tile) tagged with a transaction id. Out of line in
    // the lean build (one copy instead of one per call site).
    auto trid_write = [&](uint32_t src, uint64_t dst, uint32_t bytes, uint32_t trid) __attribute__((noinline)) {
        noc_async_write_one_packet_with_trid(src, dst, bytes, trid, write_cmd_buf, wnoc);
    };
    auto barrier_trid = [&](uint32_t trid) {
        while (!cmd_buf_idle()) {
        }
        noc_async_write_barrier_with_trid(trid, wnoc);
    };
    auto flush_trid = [&](uint32_t trid) {
        while (!cmd_buf_idle()) {
        }
        noc_async_write_flushed_with_trid(trid, wnoc);
    };
    // Moves the cursor onto the next row-padded tile at or after it; false when none is left.
    auto z_seek = [&]() __attribute__((noinline)) -> bool {
        while (true) {
            if (!zhave) {
                if (!next_run(zgen, zrun)) {
                    zdone = true;
                    return false;
                }
                zhave = true;
                zt = 0;
            }
            if (zt >= zrun.tiles) {
                zhave = false;
                continue;
            }
            if (zrun.ext.rows >= aten_softmax::TILE_DIM &&
                (zrun.ext.edge_t >= zrun.tiles || zrun.ext.edge_rows >= aten_softmax::TILE_DIM)) {
                zseq += zrun.tiles - zt;  // no row-padded tile in the rest of this run
                zhave = false;
                continue;
            }
            uint32_t rows, cols;
            tile_extent(zrun, zt, rows, cols);
            if (rows < aten_softmax::TILE_DIM && cols == aten_softmax::TILE_DIM) {
                return true;
            }
            ++zt;
            ++zseq;
        }
    };
    // Moves the cursor to store-order index >= s without pre-zeroing (the tiles before s are being / were stored).
    auto z_skip_to = [&](uint32_t s) __attribute__((noinline)) {
        while (!zdone && zseq < s) {
            if (!zhave) {
                if (!next_run(zgen, zrun)) {
                    zdone = true;
                    return;
                }
                zhave = true;
                zt = 0;
            }
            const uint32_t left = zrun.tiles - zt;
            const uint32_t need = s - zseq;
            if (left <= need) {
                zseq += left;
                zhave = false;
            } else {
                zt += need;
                zseq += need;
            }
        }
    };
    // One pre-zero step: retire the oldest in-flight tile if the window is full (non-blocking), else issue the next
    // row-padded tile's zero write(s).
    auto pre_zero_one = [&]() __attribute__((noinline)) {
        if (zi - za == PREZERO_WINDOW) {
            if (!cmd_buf_idle() ||
                !ncrisc_noc_nonposted_write_with_transaction_id_flushed(wnoc, TRID_ZERO0 + za % PREZERO_WINDOW)) {
                return;
            }
            ++za;
        }
        if (!z_seek()) {
            return;
        }
        uint32_t rows, cols;
        tile_extent(zrun, zt, rows, cols);
        const uint64_t dst = out_accessor.get_noc_addr(zrun.first_page + zt * zrun.page_stride, 0, wnoc);
        const uint32_t trid = TRID_ZERO0 + zi % PREZERO_WINDOW;
        trid_write(pad_zeros_addr, dst, out_page_bytes, trid);
        zring[zi % PREZERO_WINDOW] = zseq;
        ++zi;
        ++zt;
        ++zseq;
    };
    // the zero write of store-order tile s (and every earlier pre-zero) has been acked.
    auto ensure_zero_acked = [&](uint32_t s) __attribute__((noinline)) {
        while (za < zi && zring[za % PREZERO_WINDOW] <= s) {
            barrier_trid(TRID_ZERO0 + za % PREZERO_WINDOW);
            ++za;
        }
    };
    // cb_wait_front that pre-zeroes while the pages are not there.
    auto wait_front_zeroing = [&](uint32_t cb, uint32_t n) __attribute__((noinline)) {
        if constexpr (zp) {
            while (!zdone && !cb_pages_available_at_front(cb, n)) {
                pre_zero_one();
            }
        }
        cb_wait_front(cb, n);
    };

    // ---- the drain -------------------------------------------------------------------------------------------------
    constexpr uint32_t out_ring_tiles = get_named_compile_time_arg_val("out_ring_tiles");
    uint32_t ring_offset = 0;
    uint32_t store_seq = 0;  // store-order index of the current run's first tile
    auto store_run = [&](const Run& run) {
        const RunExtent& ext = run.ext;
        const uint32_t tiles = run.tiles;
        for (uint32_t t = 0; t < tiles;) {
            uint32_t batch = (tiles - t) < out_batch_tiles ? (tiles - t) : out_batch_tiles;
            if (batch > out_ring_tiles - ring_offset) {
                batch = out_ring_tiles - ring_offset;
            }
            {
                // Stage zones (perf_instrumentation.hpp; permanent): writer_wait = starved by compute's emit (the
                // first batch's wait also issues the pre-zero writes); writer_write = the batch's padding fill, write
                // issue and flush.
                MaybeDeviceZoneScope("writer_wait");
                if (store_seq + t == 0) {
                    wait_front_zeroing(cb_output_tiles, batch);
                } else {
                    cb_wait_front(cb_output_tiles, batch);
                }
            }
            MaybeDeviceZoneScope("writer_write");
            const uint32_t l1_base = get_read_ptr(cb_output_tiles);
            const uint32_t s0 = store_seq + t;
            const uint32_t zfront = zseq;  // row-padded tiles of this batch before zfront are pre-zeroed
            if constexpr (zp) {
                z_skip_to(s0 + batch);
            }
            auto prezeroed = [&](uint32_t i, uint32_t rows, uint32_t cols) {
                return zp && rows < aten_softmax::TILE_DIM && cols == aten_softmax::TILE_DIM && s0 + i < zfront;
            };
            if constexpr (Pad::any) {
                bool noc_zeroes = false;
                for (uint32_t i = 0; i < batch; ++i) {
                    uint32_t rows, cols;
                    tile_extent(run, t + i, rows, cols);
                    if ((rows < aten_softmax::TILE_DIM || cols < aten_softmax::TILE_DIM) && !prezeroed(i, rows, cols)) {
                        noc_zeroes |= aten_softmax::zero_padding<out_elem_bytes>(
                            pad_zeros_addr, l1_base + i * out_page_bytes, rows, cols);
                    }
                }
                if (noc_zeroes) {
                    noc_async_read_barrier();
                }
            }
            uint32_t l1_read_addr = l1_base;
            for (uint32_t i = 0; i < batch; ++i) {
                const uint32_t page = run.first_page + (t + i) * run.page_stride;
                if constexpr (zp) {
                    uint32_t rows, cols;
                    tile_extent(run, t + i, rows, cols);
                    const uint64_t dst = out_accessor.get_noc_addr(page, 0, wnoc);
                    if (prezeroed(i, rows, cols)) {
                        ensure_zero_acked(s0 + i);
                        const ValidRuns v = valid_runs(rows);
                        trid_write(l1_read_addr, dst, v.a_len, TRID_DATA);
                        trid_write(l1_read_addr + v.b_off, dst + v.b_off, v.b_len, TRID_DATA);
                    } else {
                        trid_write(l1_read_addr, dst, out_page_bytes, TRID_DATA);
                    }
                } else {
                    noc_async_write_page(page, out_accessor, l1_read_addr);
                }
                l1_read_addr += out_page_bytes;
            }
            if constexpr (zp) {
                flush_trid(TRID_DATA);
            } else {
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_output_tiles, batch);
            t += batch;
            ring_offset += batch;
            if (ring_offset == out_ring_tiles) {
                ring_offset = 0;
            }
        }
        store_seq += tiles;
    };

    if constexpr (exchange) {
        const uint32_t root_x = get_arg_val<uint32_t>(rt::ROOT_X);
        const uint32_t root_y = get_arg_val<uint32_t>(rt::ROOT_Y);
        Semaphore<> gather(sem_gather);

        constexpr uint32_t chunk_bytes = aten_softmax::FACE_DIM * sizeof(uint32_t);  // one face row (64 B)
        constexpr uint32_t gather_tile_bytes = aten_softmax::TILE_WORDS * sizeof(uint32_t);
        const uint32_t stage_addr = get_write_ptr(cb_stats_stage);
        volatile tt_l1_ptr uint32_t* stage = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage_addr);
        if constexpr (ragged) {
            for (uint32_t w = 0; w < aten_softmax::FACE_DIM; ++w) {
                stage[w] = NEG_FLT_MAX_BITS;
                stage[aten_softmax::FACE_DIM + w] = 0;
            }
        }
        const uint32_t gmax = get_write_ptr(cb_gather_max);
        const uint32_t gsum = get_write_ptr(cb_gather_sum);
        auto row_offsets = [&](uint32_t tile, uint32_t row, uint32_t& lo, uint32_t& hi) {
            lo = tile * gather_tile_bytes + aten_softmax::row_lo_word(row) * sizeof(uint32_t);
            hi = tile * gather_tile_bytes + aten_softmax::row_hi_word(row) * sizeof(uint32_t);
        };
        auto stats_write = [&](uint32_t src, uint64_t dst) {
            if constexpr (zp) {
                trid_write(src, dst, chunk_bytes, TRID_STATS);
            } else {
                noc_async_write(src, dst, chunk_bytes);
            }
        };
        auto send_piece_stats = [&](uint32_t piece, uint32_t tile, uint32_t row, uint32_t pads) {
            wait_front_zeroing(cb_stats_local, 2);
            volatile tt_l1_ptr uint32_t* stats =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_stats_local));
            const uint32_t piece_stage = stage_addr + (2 + 4 * piece) * chunk_bytes;
            volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(piece_stage);
            for (uint32_t k = 0; k < 2; ++k) {
                for (uint32_t rr = 0; rr < aten_softmax::TILE_DIM; ++rr) {
                    out[k * aten_softmax::TILE_DIM + rr] =
                        stats[k * aten_softmax::TILE_WORDS + aten_softmax::col0_word(rr)];
                }
            }
            cb_pop_front(cb_stats_local, 2);
            uint32_t lo, hi;
            row_offsets(tile, row, lo, hi);
            stats_write(piece_stage, get_noc_addr(root_x, root_y, gmax + lo));
            stats_write(piece_stage + chunk_bytes, get_noc_addr(root_x, root_y, gmax + hi));
            stats_write(piece_stage + 2 * chunk_bytes, get_noc_addr(root_x, root_y, gsum + lo));
            stats_write(piece_stage + 3 * chunk_bytes, get_noc_addr(root_x, root_y, gsum + hi));
            for (uint32_t p = 1; p <= pads; ++p) {
                row_offsets(tile + p, row, lo, hi);
                stats_write(stage_addr, get_noc_addr(root_x, root_y, gmax + lo));
                stats_write(stage_addr, get_noc_addr(root_x, root_y, gmax + hi));
                stats_write(stage_addr + chunk_bytes, get_noc_addr(root_x, root_y, gsum + lo));
                stats_write(stage_addr + chunk_bytes, get_noc_addr(root_x, root_y, gsum + hi));
            }
        };
        {
            MaybeDeviceZoneScope("writer_send_stats");  // includes the wait for compute's (m_j, s_j)
            send_piece_stats(
                0,
                get_arg_val<uint32_t>(rt::GATHER_TILE),
                get_arg_val<uint32_t>(rt::GATHER_ROW),
                get_arg_val<uint32_t>(rt::PAD_TILES));
            uint32_t pieces = 1;
            if constexpr (ragged) {
                if (tail_tiles > 0) {
                    send_piece_stats(
                        1,
                        get_arg_val<uint32_t>(rt::TAIL_GATHER_TILE),
                        get_arg_val<uint32_t>(rt::TAIL_GATHER_ROW),
                        get_arg_val<uint32_t>(rt::TAIL_PAD_TILES));
                    pieces = 2;
                }
            }
            if constexpr (zp) {
                barrier_trid(TRID_STATS);
            } else {
                noc_async_write_barrier();
            }
            // One-row split (Perf 2, online combine): this piece's gather tile's 6-bit count field.
            gather.up(noc, root_x, root_y, ragged ? pieces : (1u << (6 * get_arg_val<uint32_t>(rt::GATHER_TILE))));
        }
    }

    Gen sgen{};
    Run run{};
    while (next_run(sgen, run)) {
        store_run(run);
    }
    {
        MaybeDeviceZoneScope("writer_final_barrier");
        noc_async_write_barrier();
        // No NoC atomic of this kernel may still be in flight when it returns: the firmware takes the NoC counters when
        // the next kernel starts, and a late atomic response would leave that kernel's count one short (its
        // noc_async_atomic_barrier would never return). The remote semaphore increments above are non-posted.
        noc.async_atomic_barrier();
    }
    if constexpr (zp) {
        noc_async_write_set_trid(0, wnoc);  // untagged again
    }
}
