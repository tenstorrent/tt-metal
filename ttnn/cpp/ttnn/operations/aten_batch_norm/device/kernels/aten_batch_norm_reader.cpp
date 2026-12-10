// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_batch_norm reader (NCRISC / NoC0), regime eval_outer_stream (op_design.md).
//
// Block operations owned here:
//   load_param_rows   — row 0 of every parameter page of a (save) window, two 16-channel face-row
//                       chunks per page, into the slot layout of cb_param_rows (one barrier per window;
//                       the first x window shares x block 0's barrier).
//   load_x_block      — block_tiles consecutive tiles of this core's run: one whole-tile read per interior
//                       tile, the valid face-row runs of an edge tile (READ_VALID_ROWS); one read barrier
//                       and one push per block.
//   load_save_rows    — save-owner cores: row 0 of the running_mean / running_var pages of a save window into
//                       cb_save_rows (own CB, so cb_param_rows is free at kernel start on every core).
//   multicast_param_rows — regime eval_outer_param_mcast (param_mcast): the whole parameter table is one window
//                       on every core; the injector (the multicast sender) stages it once (load_param_rows over
//                       every page) and multicasts the staged rows to the same cb_param_rows address on every
//                       other core (ttnn.Mcast, no handshake: that CB is untouched until its window opens); a
//                       receiver waits for them at its window open. Without it every core reads its window's
//                       rows from DRAM, and at batch 1 with few channels all cores read the same few pages
//                       (one or two DRAM banks: ~4 us of serialized small reads at 64 cores, (1, 64, 112, 112)).
//                       eval_rowcol (Perf 1, param_mcast with layout last / second_last, Ct <= 8 blocks): the
//                       injector reads row 0 of every block page of every parameter once into the slot layout of a
//                       small landing CB (cb_param_landing) and multicasts only that; every receiver waits for it
//                       BEFORE its first x read (the injector's few row reads then never queue behind every core's
//                       first x block at the DRAM), and at each window open copies its own window's rows from the
//                       landing slots into its cb_param_rows staging pages (row 0 for last, column 0 for second_last:
//                       no separate column move) and pushes them at once, before the x block's barrier. The window
//                       rule and the compute kernel are unchanged. Measured (8, 64, 1000) float32 21.3 -> 15.4 us
//                       (the staging barrier was 8.7 us of the call: 110 cores reading the same 8 pages).
// Lazy push rule: the rows of every window that starts in block b are pushed AFTER block b, in window
// order, so compute never waits on rows the reader cannot yet stage.
// Parameter presence is compile-time (has_weight / has_bias): an absent parameter has no staging slot,
// its accessor is a placeholder the host binds to x, and it is never read.
// eval_rowcol (layout last / second_last): the walk's channel axis is the 32-channel block; a window stages one
// page per block and parameter (row 0 as the block's row vector, or moved to column 0 for second_last).

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "channel_window.hpp"
#include "bn_dataflow.hpp"

using bn::issue_param_row_reads;

void kernel_main() {
    // ---- compile-time args (order mirrors aten_batch_norm_program_descriptor.py) ----
    namespace ct = ::aten_batch_norm::eval_reader_ct;
    namespace rt = ::aten_batch_norm::eval_reader_rt;
    namespace common = ::aten_batch_norm::eval_reader_common;
    constexpr uint32_t block_tiles = get_compile_time_arg_val(ct::BLOCK_TILES);
    constexpr uint32_t plane_tiles = get_compile_time_arg_val(ct::PLANE_TILES);
    constexpr uint32_t num_channels = get_compile_time_arg_val(ct::NUM_UNITS);
    constexpr uint32_t ht_tiles = get_compile_time_arg_val(ct::HT_TILES);
    constexpr uint32_t wt_tiles = get_compile_time_arg_val(ct::WT_TILES);
    constexpr uint32_t h_valid_last = get_compile_time_arg_val(ct::H_VALID_LAST);
    constexpr uint32_t w_valid_last = get_compile_time_arg_val(ct::W_VALID_LAST);
    constexpr bool has_row_pad = get_compile_time_arg_val(ct::HAS_ROW_PAD) != 0;
    constexpr bool has_col_pad = get_compile_time_arg_val(ct::HAS_COL_PAD) != 0;
    constexpr uint32_t table_tiles = get_compile_time_arg_val(ct::TABLE_TILES);
    constexpr uint32_t slot_bytes = get_compile_time_arg_val(ct::SLOT_BYTES);
    constexpr uint32_t window_channels_max = get_compile_time_arg_val(ct::WINDOW_UNITS_MAX);
    constexpr uint32_t window_param_tiles_max = get_compile_time_arg_val(ct::WINDOW_PARAM_TILES_MAX);
    constexpr uint32_t num_params = get_compile_time_arg_val(ct::NUM_PARAMS);
    constexpr uint32_t weight_slot = get_compile_time_arg_val(ct::WEIGHT_SLOT);
    constexpr uint32_t bias_slot = get_compile_time_arg_val(ct::BIAS_SLOT);
    constexpr uint32_t rmean_slot = get_compile_time_arg_val(ct::RMEAN_SLOT);
    constexpr uint32_t rvar_slot = get_compile_time_arg_val(ct::RVAR_SLOT);
    constexpr bool read_valid_rows = get_compile_time_arg_val(ct::READ_VALID_ROWS) != 0;
    constexpr uint32_t x_elem_bytes = get_compile_time_arg_val(ct::X_ELEM_BYTES);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t param_elem_bytes = get_compile_time_arg_val(ct::PARAM_ELEM_BYTES);
    constexpr uint32_t param_page_bytes = get_compile_time_arg_val(ct::PARAM_PAGE_BYTES);
    constexpr bool has_weight = get_compile_time_arg_val(ct::HAS_WEIGHT) != 0;
    constexpr bool has_bias = get_compile_time_arg_val(ct::HAS_BIAS) != 0;
    constexpr uint32_t layout = get_compile_time_arg_val(ct::LAYOUT);             // bn::LAYOUT_*
    constexpr bool param_mcast = get_compile_time_arg_val(ct::PARAM_MCAST) != 0;  // eval_outer_param_mcast
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    [[maybe_unused]] constexpr auto weight_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    [[maybe_unused]] constexpr auto bias_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();
    constexpr auto rmean_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    constexpr auto rvar_args = TensorAccessorArgs<rmean_args.next_compile_time_args_offset()>();

    constexpr uint32_t rows_pages = num_params * table_tiles;                 // nominal cb_param_rows quantum
    constexpr uint32_t save_rows_pages = bn::SAVE_ROWS_PARAMS * table_tiles;  // cb_save_rows quantum (rm, rv)
    constexpr uint32_t stage_bytes = table_tiles * param_page_bytes;
    constexpr uint32_t row_bytes = bn::CHANNELS_PER_SLOT * param_elem_bytes;
    constexpr uint32_t param_face_bytes = bn::FACE_ELEMS * param_elem_bytes;

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t weight_addr = get_common_arg_val<uint32_t>(common::WEIGHT_ADDR);
    const uint32_t bias_addr = get_common_arg_val<uint32_t>(common::BIAS_ADDR);
    const uint32_t rmean_addr = get_common_arg_val<uint32_t>(common::RMEAN_ADDR);
    const uint32_t rvar_addr = get_common_arg_val<uint32_t>(common::RVAR_ADDR);
    const uint32_t tile_start = get_arg_val<uint32_t>(rt::TILE_START);
    const uint32_t core_tiles = get_arg_val<uint32_t>(rt::CORE_TILES);
    const uint32_t save_lo = get_arg_val<uint32_t>(rt::SAVE_LO);
    const uint32_t save_count = get_arg_val<uint32_t>(rt::SAVE_COUNT);

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    [[maybe_unused]] const auto weight_acc = TensorAccessor(weight_args, weight_addr, param_page_bytes);
    [[maybe_unused]] const auto bias_acc = TensorAccessor(bias_args, bias_addr, param_page_bytes);
    const auto rmean_acc = TensorAccessor(rmean_args, rmean_addr, param_page_bytes);
    const auto rvar_acc = TensorAccessor(rvar_args, rvar_addr, param_page_bytes);

    // load_param_rows (channels outer): row 0 of pages [pt_lo, pt_lo + pt_count) of every given parameter into its
    // staging slot of the cb_param_rows window at rows_l1.
    auto stage_outer_rows = [&](uint32_t rows_l1, uint32_t pt_lo, uint32_t pt_count) {
        if constexpr (has_weight) {
            issue_param_row_reads(
                weight_acc,
                rows_l1 + weight_slot * stage_bytes,
                pt_lo,
                pt_count,
                slot_bytes,
                row_bytes,
                param_face_bytes);
        }
        if constexpr (has_bias) {
            issue_param_row_reads(
                bias_acc, rows_l1 + bias_slot * stage_bytes, pt_lo, pt_count, slot_bytes, row_bytes, param_face_bytes);
        }
        issue_param_row_reads(
            rmean_acc, rows_l1 + rmean_slot * stage_bytes, pt_lo, pt_count, slot_bytes, row_bytes, param_face_bytes);
        issue_param_row_reads(
            rvar_acc, rows_l1 + rvar_slot * stage_bytes, pt_lo, pt_count, slot_bytes, row_bytes, param_face_bytes);
    };

    // ---- multicast_param_rows, injector side (param_mcast): the whole table, read once for every core ----
    constexpr auto param_mc = dataflow_kernel_lib::McastArgs<
        get_named_compile_time_arg_val("param_mcast_ct_offset"),
        get_named_compile_time_arg_val("param_mcast_rt_offset")>();
    Noc noc;
    auto param_sender = param_mc.optional_sender(noc);
    auto param_receiver = param_mc.optional_receiver(noc);
    // eval_rowcol multicast: the landing slots (num_channels = Ct block pages x 2 slots per parameter).
    constexpr bool rowcol_mcast = param_mcast && layout != bn::LAYOUT_OUTER;
    constexpr uint32_t land_param_bytes = num_channels * 2 * slot_bytes;
    uint32_t land_l1 = 0;
    if constexpr (param_mcast) {
        if constexpr (rowcol_mcast) {
            land_l1 = get_write_ptr(bn::cb_param_landing);
            if (param_sender) {
                MaybeDeviceZoneScope("reader_param_mcast_send");
                if constexpr (has_weight) {
                    issue_param_row_reads(
                        weight_acc,
                        land_l1 + weight_slot * land_param_bytes,
                        0,
                        num_channels,
                        slot_bytes,
                        row_bytes,
                        param_face_bytes);
                }
                if constexpr (has_bias) {
                    issue_param_row_reads(
                        bias_acc,
                        land_l1 + bias_slot * land_param_bytes,
                        0,
                        num_channels,
                        slot_bytes,
                        row_bytes,
                        param_face_bytes);
                }
                issue_param_row_reads(
                    rmean_acc,
                    land_l1 + rmean_slot * land_param_bytes,
                    0,
                    num_channels,
                    slot_bytes,
                    row_bytes,
                    param_face_bytes);
                issue_param_row_reads(
                    rvar_acc,
                    land_l1 + rvar_slot * land_param_bytes,
                    0,
                    num_channels,
                    slot_bytes,
                    row_bytes,
                    param_face_bytes);
                noc_async_read_barrier();
                param_sender->send(land_l1, land_l1, num_params * land_param_bytes);
            } else {
                MaybeDeviceZoneScope("reader_param_mcast_wait");
                param_receiver->receive();  // before any x read (see the head comment)
            }
        } else if (param_sender) {
            MaybeDeviceZoneScope("reader_param_mcast_send");
            cb_reserve_back(bn::cb_param_rows, rows_pages);  // pushed at this core's own window open
            const uint32_t rows_l1 = get_write_ptr(bn::cb_param_rows);
            stage_outer_rows(rows_l1, 0, (num_channels - 1) / bn::CHANNELS_PER_PAGE + 1);
            noc_async_read_barrier();
            param_sender->send(rows_l1, rows_l1, rows_pages * param_page_bytes);
        }
    }
    // eval_rowcol multicast: window pages [pt_lo, pt_lo + pt_count) of every parameter from the landing slots into the
    // staging pages at rows_l1 (window-relative), 16 lanes at a time (loads back to back, then stores). second_last:
    // channel k -> row k, column 0 (face 0 rows 0..15, face 2 rows 0..15); last: channel k -> row 0, column k.
    auto scatter_window = [&](uint32_t rows_l1, uint32_t pt_lo, uint32_t pt_count) {
        using Elem = std::conditional_t<param_elem_bytes == 4, uint32_t, uint16_t>;
        asm volatile("fence" ::: "memory");  // landed by NoC: drop stale L1-cache lines
        constexpr uint32_t stride = layout == bn::LAYOUT_SECOND_LAST ? bn::FACE_DIM : 1;
        constexpr uint32_t second_face = (layout == bn::LAYOUT_SECOND_LAST ? 2 : 1) * bn::FACE_ELEMS;
        for (uint32_t s = 0; s < num_params; ++s) {
            for (uint32_t j = 0; j < pt_count; ++j) {
                const Elem* src0 =
                    reinterpret_cast<const Elem*>(land_l1 + s * land_param_bytes + (pt_lo + j) * 2 * slot_bytes);
                const Elem* src1 = src0 + slot_bytes / param_elem_bytes;
                Elem* dst0 = reinterpret_cast<Elem*>(rows_l1 + s * stage_bytes + j * param_page_bytes);
                Elem* dst1 = dst0 + second_face;
                Elem v[bn::FACE_DIM];
#pragma GCC unroll 16
                for (uint32_t k = 0; k < bn::FACE_DIM; ++k) {
                    v[k] = src0[k];
                }
#pragma GCC unroll 16
                for (uint32_t k = 0; k < bn::FACE_DIM; ++k) {
                    dst0[k * stride] = v[k];
                }
#pragma GCC unroll 16
                for (uint32_t k = 0; k < bn::FACE_DIM; ++k) {
                    v[k] = src1[k];
                }
#pragma GCC unroll 16
                for (uint32_t k = 0; k < bn::FACE_DIM; ++k) {
                    dst1[k * stride] = v[k];
                }
            }
        }
        asm volatile("" ::: "memory");
    };

    // ---- load_save_rows (owner cores): running_mean / running_var rows only ----
    const uint32_t save_windows = bn::num_save_windows(save_count, window_param_tiles_max);
    for (uint32_t sw = 0; sw < save_windows; ++sw) {
        MaybeDeviceZoneScope("reader_save_rows");
        const uint32_t pt_lo = bn::save_window_pt_lo(save_lo, sw, window_param_tiles_max);
        const uint32_t pt_count = bn::save_window_pt_count(save_count, sw, window_param_tiles_max);
        cb_reserve_back(bn::cb_save_rows, save_rows_pages);
        const uint32_t rows_l1 = get_write_ptr(bn::cb_save_rows);
        issue_param_row_reads(
            rmean_acc,
            rows_l1 + bn::SAVE_ROWS_RMEAN * stage_bytes,
            pt_lo,
            pt_count,
            slot_bytes,
            row_bytes,
            param_face_bytes);
        issue_param_row_reads(
            rvar_acc,
            rows_l1 + bn::SAVE_ROWS_RVAR * stage_bytes,
            pt_lo,
            pt_count,
            slot_bytes,
            row_bytes,
            param_face_bytes);
        noc_async_read_barrier();
        cb_push_back(bn::cb_save_rows, save_rows_pages);
    }

    if (core_tiles == 0) {
        return;
    }

    // ---- per-class read runs (CT-derived) ----
    bn::ReadRuns class_runs[4];
    for (uint32_t cls = 0; cls < 4; ++cls) {
        class_runs[cls] = bn::tile_read_runs(cls, h_valid_last, w_valid_last, x_elem_bytes, read_valid_rows);
    }

    bn::TileCursor cur;
    cur.init(plane_tiles, num_channels, ht_tiles, wt_tiles, has_row_pad, has_col_pad, tile_start);
    const uint32_t p_last = (tile_start + core_tiles - 1) / plane_tiles;
    bn::ChannelWindow window{};
    bool have_window = false;

    // Zones (permanent): reader_x_total = the whole x stream; per block reader_x_reserve (back-pressure from compute),
    // reader_window_rows (a window's rows: DRAM reads or the multicast's data-ready wait + the shared barrier) and
    // reader_x_barrier (the block's read barrier). Issue time = total - the three.
    MaybeDeviceZoneScope("reader_x_total");
    const uint32_t num_blocks = (core_tiles + block_tiles - 1) / block_tiles;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const uint32_t block_start = b * block_tiles;
        const uint32_t n = (core_tiles - block_start) < block_tiles ? (core_tiles - block_start) : block_tiles;

        // load_x_block: issue every read of the block.
        {
            MaybeDeviceZoneScope("reader_x_reserve");
            cb_reserve_back(bn::cb_x_tiles, n);
        }
        const uint32_t x_l1 = get_write_ptr(bn::cb_x_tiles);
        const bn::TileCursor block_cursor = cur;
        uint32_t t = tile_start + block_start;
        for (uint32_t i = 0; i < n; ++i, ++t) {
            const bn::ReadRuns& runs = class_runs[bn::layout_tile_class<layout>(cur, cur.c, num_channels)];
            uint32_t x_page = t;
            if constexpr (layout == bn::LAYOUT_LAST) {
                x_page = bn::x_page<layout>(0, cur.c, cur.l, num_channels, plane_tiles);  // column-major walk
            }
            const uint64_t page = x_acc.get_noc_addr(x_page);
            const uint32_t slot_l1 = x_l1 + i * x_page_bytes;
#ifndef BN_ABLATE_X_READS  // perf ablation (program descriptor ABLATE): the x payload stubbed, the sync kept
            for (uint32_t r = 0; r < runs.count; ++r) {
                noc_async_read(page + runs.offset[r], slot_l1 + runs.offset[r], runs.size[r]);
            }
#endif
            cur.advance();
        }

        // load_param_rows for every window whose first tile lies in this block (lazy push rule).
        bool x_pushed = false;
        bn::TileCursor wc = block_cursor;
        for (uint32_t i = 0; i < n; ++i) {
            if (bn::window_opens_here(wc, block_start + i == 0, have_window, window)) {
                MaybeDeviceZoneScope("reader_window_rows");
                // eval_outer_param_mcast: the window is the whole table (every channel: opened once, at the run's first
                // tile); the eval_rowcol multicast keeps the per-core window rule (the landing slots hold every block).
                const uint32_t planes_left = (param_mcast && !rowcol_mcast) ? num_channels : p_last - wc.p + 1;
                window = bn::open_window<layout>(wc.c, planes_left, num_channels, window_channels_max);
                have_window = true;
                if constexpr (rowcol_mcast) {
                    // The rows are in L1 (landed before the first x read): publish them now; the x block keeps its
                    // own barrier below.
                    cb_reserve_back(bn::cb_param_rows, rows_pages);
                    scatter_window(get_write_ptr(bn::cb_param_rows), window.pt_lo, window.pt_count);
                    cb_push_back(bn::cb_param_rows, rows_pages);
                    wc.advance();
                    continue;
                } else if constexpr (param_mcast) {
                    if (!param_sender) {  // the injector staged (and reserved) its rows before the save windows
                        cb_reserve_back(bn::cb_param_rows, rows_pages);
                        param_receiver->receive();
                    }
                } else if constexpr (layout != bn::LAYOUT_OUTER) {
                    cb_reserve_back(bn::cb_param_rows, rows_pages);
                    const uint32_t rows_l1 = get_write_ptr(bn::cb_param_rows);
                    // One staging page per block and parameter (the block's row / column vector).
                    auto stage = [&](const auto& acc, uint32_t slot) {
                        bn::stage_param_vecs<layout, param_elem_bytes>(
                            acc,
                            rows_l1 + slot * stage_bytes,
                            window.pt_lo,
                            window.pt_count,
                            param_page_bytes,
                            row_bytes,
                            param_face_bytes);
                    };
                    if constexpr (has_weight) {
                        stage(weight_acc, weight_slot);
                    }
                    if constexpr (has_bias) {
                        stage(bias_acc, bias_slot);
                    }
                    stage(rmean_acc, rmean_slot);
                    stage(rvar_acc, rvar_slot);
                } else {
                    cb_reserve_back(bn::cb_param_rows, rows_pages);
                    stage_outer_rows(get_write_ptr(bn::cb_param_rows), window.pt_lo, window.pt_count);
                }
                noc_async_read_barrier();
                if (!x_pushed) {
                    cb_push_back(bn::cb_x_tiles, n);
                    x_pushed = true;
                }
                cb_push_back(bn::cb_param_rows, rows_pages);
            }
            wc.advance();
        }
        if (!x_pushed) {
            {
                MaybeDeviceZoneScope("reader_x_barrier");
                noc_async_read_barrier();
            }
            cb_push_back(bn::cb_x_tiles, n);
        }
    }
    if constexpr (param_mcast) {
        if (param_sender) {
            noc_async_write_barrier();  // the multicast writes acknowledged before the kernel ends
        }
    }
}
