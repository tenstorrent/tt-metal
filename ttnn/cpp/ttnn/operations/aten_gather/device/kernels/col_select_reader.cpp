// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf 2 / I7 (graduated from perf_experiments/col_select_pickers) — READER (NCRISC, NoC0) of col_select.
//
// Work unit (CT rsplit, col_select_pick.hpp): 1 = one output tile, as the op's col_select_reader.cpp; 2 = one row half
// of an output tile (faces 2h, 2h + 1: twice the units, so twice the cores, each staging and copying half the bytes).
// Units are ordered (row_tile * rsplit + h, C), so a block (this core's units of one unit row) stages one x (half) row.
// Same ids fetch as the op. Two stage modes (CT stage_mode):
//   0 dedup  the op's stage: per output tile the distinct source tiles of its columns, deduped within a block, read
//   into
//            a reader-private ring of x_slots tiles (index-dependent: issued after the tile's ids land).
//   1 row    the whole x tile row of the block (rsplit 2: the unit's two faces of every tile, compact) in a slot (block
//            n -> slot n % stage_depth); the fresh slots' rows are issued at kernel start (index-independent). A block
//            whose slot is fresh and whose tile row is owned by >= 2 such cores is GROUP-SHARED (col_select_share.hpp):
//            each participant reads only its slice of the row's tiles from DRAM and pushes it into every peer's slot
//            (east peers here on NoC0, west peers by the writer on NoC1); it waits its slot semaphore for its peers'
//            slices.
// Copy (both modes): per output tile the reader reserves the cb_out page, writes the tile's plan (col_select_pick.hpp:
// the L1 source address of each output column) into cb_plan, publishes the tile ready on cb_ready's tiles_received
// stream counter (the writer and the TRISC pickers wait on it), copies its own units [0, cum1) and pushes the page (=
// its units done). plan_depth >= out_depth: a plan page is rewritten only after the writer popped the cb_out page of
// the tile that used it, i.e. after every picker finished that tile. Ring safety with several pickers: before the
// reader overwrites stage memory a picker may still read (dedup: ring slots of tile i - read_ahead - 2, x_slots =
// (read_ahead + 2) * block_slots; row: the slot of block n - stage_depth) it waits every picker's done counter.
//
// Helper bypass (justification): no kernel_lib helper copies single tile columns (RISC loads / stores keep the bits);
// the TRISC pickers sync on CB stream counters because the compute-API CB calls are thread-specific; the slice push is
// raw NoC (col_select_share.hpp).

#include <stdint.h>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "row_gather_common.hpp"
#include "col_select_pick.hpp"
#include "col_select_share.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

void kernel_main() {
    namespace ct = ::aten_gather::col_select::reader_ct;
    namespace common = ::aten_gather::col_select::reader_common;
    namespace rt = ::aten_gather::col_select::reader_rt;
    namespace stage = ::aten_gather::col_select::stage;
    // ---- compile-time args ----
    constexpr uint32_t cb_ids = get_compile_time_arg_val(ct::CB_IDS);
    constexpr uint32_t cb_x_slots = get_compile_time_arg_val(ct::CB_X_SLOTS);  // dedup ring / row-stage slots
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t ids_depth = get_compile_time_arg_val(ct::IDS_DEPTH);
    constexpr uint32_t x_slots = get_compile_time_arg_val(ct::X_SLOTS);  // dedup: ring tiles; row: stage_depth
    constexpr uint32_t block_slots = get_compile_time_arg_val(ct::BLOCK_SLOTS);
    constexpr uint32_t read_ahead = get_compile_time_arg_val(ct::READ_AHEAD);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t ids_span_bytes = get_compile_time_arg_val(ct::IDS_SPAN_BYTES);
    constexpr uint32_t x_page_bytes = get_compile_time_arg_val(ct::X_PAGE_BYTES);
    constexpr uint32_t index_page_bytes = get_compile_time_arg_val(ct::INDEX_PAGE_BYTES);
    constexpr uint32_t dedup_buckets = get_compile_time_arg_val(ct::DEDUP_BUCKETS);
    constexpr uint32_t stage_mode = get_compile_time_arg_val(ct::STAGE_MODE);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(ct::CB_PLAN);
    constexpr uint32_t plan_depth = get_compile_time_arg_val(ct::PLAN_DEPTH);
    constexpr uint32_t num_trisc = get_compile_time_arg_val(ct::NUM_TRISC);
    constexpr uint32_t writer_picks = get_compile_time_arg_val(ct::WRITER_PICKS);
    constexpr uint32_t cum1 = get_compile_time_arg_val(ct::CUM1);
    constexpr uint32_t cb_ready = get_compile_time_arg_val(ct::CB_READY);
    constexpr uint32_t cb_done0 = get_compile_time_arg_val(ct::CB_DONE0);    // TRISC t: cb_done0 + t; writer: + 3
    constexpr uint32_t cb_slice = get_compile_time_arg_val(ct::CB_SLICE);    // row: shared slices landed
    constexpr uint32_t sem0 = get_compile_time_arg_val(ct::SEM0);            // row: slot semaphores
    constexpr uint32_t row_bytes = get_compile_time_arg_val(ct::ROW_BYTES);  // row: one stage slot
    constexpr uint32_t rsplit = get_compile_time_arg_val(ct::RSPLIT);        // 1: tiles; 2: row halves of tiles
    constexpr uint32_t stride = rsplit == 1 ? tile_bytes : 2 * face_bytes;
    constexpr auto x_args = TensorAccessorArgs<ct::COUNT>();
    constexpr auto index_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    constexpr bool multi = num_trisc > 0 || writer_picks != 0;
    constexpr uint32_t ids_per_face_row = ids_face_row_bytes / sizeof(int32_t);
    constexpr uint32_t ids_face_elems = ids_face_bytes / sizeof(int32_t);
    constexpr uint32_t window = read_ahead + 1;
    constexpr uint32_t stage_depth = x_slots;  // row mode
    // row mode: a source tile's unit bytes (the tile; rsplit 2: its two faces of the unit's half) sit `stride` apart in
    // the slot, compact, so a slice is one contiguous range

    static_assert(elem_bytes == 2 || elem_bytes == 4, "2- or 4-byte elements");
    static_assert(face_row_bytes == FACE_WIDTH * elem_bytes && face_bytes == FACE_HEIGHT * face_row_bytes);
    static_assert(ids_depth >= 1 && read_ahead >= 1);
    static_assert(ids_depth + window <= NOC_MAX_TRANSACTION_ID, "trid ring exceeds the NoC id range");
    static_assert(stage_mode != stage::DEDUP || block_slots >= TILE_WIDTH);
    static_assert(stage_mode != stage::DEDUP || x_slots >= (window + (multi ? 1 : 0)) * block_slots, "ring safety");
    static_assert(stage_mode != stage::DEDUP || dedup_buckets >= 2 * block_slots);
    static_assert(stage_mode != stage::ROW || (stage_depth >= 1 && ids_depth + stage_depth <= NOC_MAX_TRANSACTION_ID));
    static_assert(tile_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0, "x slots must stay aligned");
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE && ids_span_bytes <= NOC_MAX_BURST_SIZE, "one packet per read");
    static_assert(ids_per_face_row == FACE_WIDTH);
    static_assert(cum1 <= 256);

    // ---- runtime args ----
    const uint32_t x_addr = get_common_arg_val<uint32_t>(common::X_ADDR);
    const uint32_t index_addr = get_common_arg_val<uint32_t>(common::INDEX_ADDR);
    const uint32_t x_cols = get_common_arg_val<uint32_t>(common::X_COLS);
    const uint32_t x_col_tiles = get_common_arg_val<uint32_t>(common::X_COL_TILES);
    const uint32_t tensor_rows = get_common_arg_val<uint32_t>(common::TENSOR_ROWS);
    const uint32_t tensor_row_tiles = get_common_arg_val<uint32_t>(common::TENSOR_ROW_TILES);
    const uint32_t out_col_tiles = get_common_arg_val<uint32_t>(common::OUT_COL_TILES);
    const uint32_t num_ids = get_common_arg_val<uint32_t>(common::NUM_IDS);
    const uint32_t core_first_tile = get_arg_val<uint32_t>(rt::FIRST_TILE);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(rt::NUM_TILES);
    const uint32_t me = get_arg_val<uint32_t>(rt::ME);  // row mode: walk position; CsBlock words from rt::BLOCKS

    if (core_num_tiles == 0) {
        return;
    }

    const auto x_acc = TensorAccessor(x_args, x_addr, x_page_bytes);
    const auto index_acc = TensorAccessor(index_args, index_addr, index_page_bytes);
    const Noc noc;  // NoC0

    const int32_t last_col = static_cast<int32_t>(x_cols) - 1;
    const uint32_t end = core_first_tile + core_num_tiles;
    auto tile_at = [&](uint32_t u) {
        return cs::tile_at<rsplit>(u, out_col_tiles, tensor_row_tiles, tensor_rows, num_ids);
    };
    auto read_off_of = [](const cs::Tile& t) { return cs::read_off<face_row_bytes, face_bytes, tile_bytes>(t); };
    auto read_len_of = [](const cs::Tile& t) { return cs::read_len<face_row_bytes, face_bytes, tile_bytes>(t); };

    // every other picker has finished tiles [0, count)
    auto wait_pickers = [&](uint32_t count) {
        if constexpr (multi) {
            MaybeDeviceZoneScope("cs_ring_wait");
            for (uint32_t t = 0; t < num_trisc; ++t) {
                while (!cs::counter_reached(get_cb_tiles_received_ptr(cb_done0 + t), count)) {
                }
            }
            if constexpr (writer_picks) {
                while (!cs::counter_reached(get_cb_tiles_received_ptr(cb_done0 + 3), count)) {
                }
            }
        }
    };

    // ---- fetch_ids_block: one index tile per output tile, ids_depth tiles ahead ----
    const uint32_t ids_base = get_write_ptr(cb_ids);
    auto fetch_ids_block = [&](uint32_t slot, const cs::Tile& t) {
        const uint32_t bytes = t.cols <= ids_per_face_row ? ids_face_row_bytes : ids_span_bytes;
        dataflow_kernel_lib::set_read_trid(noc, slot + 1);
        noc_async_read<ids_span_bytes>(index_acc.get_noc_addr(t.col_tile, 0), ids_base + slot * ids_span_bytes, bytes);
    };
    auto resolve_ids = [&](uint32_t ids_slot, const cs::Tile& t, uint32_t* src_col) {
        dataflow_kernel_lib::async_read_barrier_with_trid(noc, ids_slot + 1);  // also invalidates the L1 cache
        // plain loads after the barrier (cache invalidated): independent, so they pipeline
        const tt_l1_ptr int32_t* ids = reinterpret_cast<const tt_l1_ptr int32_t*>(ids_base + ids_slot * ids_span_bytes);
        if (t.cols == TILE_WIDTH) {
#pragma GCC unroll 16
            for (uint32_t j = 0; j < FACE_WIDTH; ++j) {
                src_col[j] = clamp_entry(ids[j], last_col);
            }
#pragma GCC unroll 16
            for (uint32_t j = 0; j < FACE_WIDTH; ++j) {
                src_col[FACE_WIDTH + j] = clamp_entry(ids[ids_face_elems + j], last_col);
            }
        } else {
            for (uint32_t j = 0; j < t.cols; ++j) {
                const uint32_t e = j < ids_per_face_row ? j : ids_face_elems + (j - ids_per_face_row);
                src_col[j] = clamp_entry(ids[e], last_col);
            }
        }
    };

    const uint32_t slots_base = get_write_ptr(cb_x_slots);
    const uint32_t plan_base = get_write_ptr(cb_plan);

    // ---- copy_block: reserve the page, publish the plan, pick this RISC's units, push ----
    auto copy_block = [&](uint32_t i, const cs::Tile& t, const uint32_t* srcs, uint32_t land_trid) {
        {
            MaybeDeviceZoneScope("cs_copy_wait");
            cb_reserve_back(cb_out, 1);
            if (land_trid != 0) {
                dataflow_kernel_lib::async_read_barrier_with_trid(noc, land_trid);  // cache invalidated
            }
        }
        MaybeDeviceZoneScope("cs_copy");
        const uint32_t page = get_write_ptr(cb_out);
        const uint32_t plan = plan_base + (i % plan_depth) * cs::PLAN_BYTES;
        if constexpr (multi) {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
            for (uint32_t j = 0; j < t.cols; ++j) {
                p[j] = srcs[j];
            }
            asm volatile("fence" ::: "memory");  // the plan is in L1 before the ready count
            *get_cb_tiles_received_ptr(cb_ready) = i + 1;
            const uint32_t nu = cs::num_units(t);
            // the reader's own units read the plan back from L1 (one path for every picker)
            cs::pick_units<elem_bytes, face_row_bytes, face_bytes>(plan, page, t, 0, cs::picker_bound(cum1, nu));
        } else {
            volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(plan);
            for (uint32_t j = 0; j < t.cols; ++j) {
                p[j] = srcs[j];
            }
            cs::pick_units<elem_bytes, face_row_bytes, face_bytes>(plan, page, t, 0, cs::num_units(t));
        }
        cb_push_back(cb_out, 1);
    };

    uint32_t fetch_u = core_first_tile;
    for (uint32_t slot = 0; slot < ids_depth && fetch_u < end; ++slot, ++fetch_u) {
        fetch_ids_block(slot, tile_at(fetch_u));
    }

    if constexpr (stage_mode == stage::DEDUP) {
        // ================= dedup stage (the op's) =================
        uint32_t next_pos = 0;
        uint32_t block_used = 0;
        uint32_t block_row_tile = 0xFFFFFFFF;
        DedupTable<dedup_buckets> table;
        uint32_t col_src[window][TILE_WIDTH];
        uint32_t new_tc[TILE_WIDTH];
        auto slot_addr = [&](uint32_t pos) { return slots_base + (pos % x_slots) * tile_bytes; };
        auto tile_trid = [](uint32_t i) { return ids_depth + 1 + (i % window); };

        auto stage_block = [&](uint32_t i, uint32_t ids_slot, const cs::Tile& t) {
            uint32_t src_col[TILE_WIDTH];
            resolve_ids(ids_slot, t, src_col);
            if (t.rows == 0) {
                return;  // an all-padding row half: nothing to copy (the writer zeroes it)
            }
            uint32_t pos[TILE_WIDTH];
            uint32_t fresh = 0;
            bool fits = t.vrow == block_row_tile;
            if (fits) {
                for (uint32_t j = 0; j < t.cols && fits; ++j) {
                    if (!table.find_or_insert(src_col[j] / TILE_WIDTH, next_pos + fresh, pos[j])) {
                        new_tc[fresh++] = src_col[j] / TILE_WIDTH;
                        fits = block_used + fresh <= block_slots;
                    }
                }
            }
            if (!fits) {
                table.clear();
                block_used = 0;
                block_row_tile = t.vrow;
                fresh = 0;
                for (uint32_t j = 0; j < t.cols; ++j) {
                    if (!table.find_or_insert(src_col[j] / TILE_WIDTH, next_pos + fresh, pos[j])) {
                        new_tc[fresh++] = src_col[j] / TILE_WIDTH;
                    }
                }
            }
            const uint32_t read_off = read_off_of(t);
            const uint32_t read_bytes = read_len_of(t);
            const uint32_t x_row_base = t.row_tile * x_col_tiles;
            dataflow_kernel_lib::set_read_trid(noc, tile_trid(i));
            for (uint32_t q = 0; q < fresh; ++q) {
                noc_async_read<tile_bytes>(
                    x_acc.get_noc_addr(x_row_base + new_tc[q], read_off),
                    slot_addr(next_pos + q) + read_off,
                    read_bytes);
            }
            next_pos += fresh;
            block_used += fresh;
            uint32_t* srcs = col_src[i % window];
            for (uint32_t j = 0; j < t.cols; ++j) {
                const uint32_t c = src_col[j] & (TILE_WIDTH - 1);
                srcs[j] = slot_addr(pos[j]) + (c >= FACE_WIDTH ? face_bytes : 0) + (c & (FACE_WIDTH - 1)) * elem_bytes;
            }
        };

        cs::Tile pending[window];
        for (uint32_t i = 0; i < core_num_tiles; ++i) {
            const cs::Tile t = tile_at(core_first_tile + i);
            const uint32_t ids_slot = i % ids_depth;
            if constexpr (multi) {
                if (i >= read_ahead + 2) {
                    wait_pickers(i - read_ahead - 1);  // ring slots of tiles <= i - read_ahead - 2 are free
                }
            }
            {
                MaybeDeviceZoneScope("cs_stage");
                stage_block(i, ids_slot, t);
            }
            if (fetch_u < end) {
                fetch_ids_block(ids_slot, tile_at(fetch_u));
                ++fetch_u;
            }
            pending[i % window] = t;
            if (i >= read_ahead) {
                const uint32_t k = i - read_ahead;
                copy_block(k, pending[k % window], col_src[k % window], tile_trid(k));
            }
        }
        const uint32_t first_left = core_num_tiles > read_ahead ? core_num_tiles - read_ahead : 0;
        for (uint32_t k = first_left; k < core_num_tiles; ++k) {
            copy_block(k, pending[k % window], col_src[k % window], tile_trid(k));
        }
    } else {
        // ================= row stage (whole tile row per block, group-shared when fresh) =================
        auto stage_trid = [](uint32_t s) { return ids_depth + 1 + s; };
        auto slot_of = [](uint32_t n) { return n % stage_depth; };
        // block n: first local tile, length, tile row
        struct Blk {
            uint32_t i0, len, row_tile, off, bytes;
        };
        auto block_at = [&](uint32_t i0) {
            Blk b;
            b.i0 = i0;
            const cs::Tile t = tile_at(core_first_tile + i0);
            b.row_tile = t.row_tile;
            b.off = read_off_of(t);
            b.bytes = read_len_of(t);
            const uint32_t to_row_end = out_col_tiles - t.col_tile;
            const uint32_t to_end = core_num_tiles - i0;
            b.len = to_row_end < to_end ? to_row_end : to_end;
            return b;
        };
        auto issue_row = [&](const Blk& b, uint32_t s, uint32_t t0, uint32_t t1) {
            if (b.bytes == 0) {
                return;  // an all-padding row half
            }
            const uint32_t x_row_base = b.row_tile * x_col_tiles;
            const uint32_t dst = slots_base + s * row_bytes;
            dataflow_kernel_lib::set_read_trid(noc, stage_trid(s));
            for (uint32_t q = t0; q < t1; ++q) {
                noc_async_read<tile_bytes>(x_acc.get_noc_addr(x_row_base + q, b.off), dst + q * stride, b.bytes);
            }
        };

        // tile i's plan (ids -> L1 source addresses in the slot at slot_base), then the ids slot takes the next tile
        auto resolve_row = [&](uint32_t i, uint32_t slot_base, uint32_t* srcs) {
            MaybeDeviceZoneScope("cs_resolve");
            const cs::Tile t = tile_at(core_first_tile + i);
            const uint32_t ids_slot = i % ids_depth;
            uint32_t src_col[TILE_WIDTH];
            resolve_ids(ids_slot, t, src_col);
            // the picks add the tile row's offset (rows >= 16: + 2 face_bytes): a compact half-stage entry is based
            // read_off below its bytes
            const uint32_t base = slot_base - read_off_of(t);
            for (uint32_t j = 0; j < t.cols; ++j) {
                const uint32_t v = src_col[j];
                srcs[j] = base + (v / TILE_WIDTH) * stride + ((v >> 4) & 1) * face_bytes +
                          (v & (FACE_WIDTH - 1)) * elem_bytes;
            }
            if (fetch_u < end) {
                fetch_ids_block(ids_slot, tile_at(fetch_u));
                ++fetch_u;
            }
        };
        uint32_t srcs0[TILE_WIDTH];

        // fresh blocks (n < stage_depth): issue every one's reads now (shared: this core's slice only)
        Blk fresh_blk[stage_depth];
        CsBlock fresh_grp[stage_depth];
        uint32_t num_fresh = 0;
        {
            MaybeDeviceZoneScope("cs_row_issue");
            for (uint32_t i0 = 0; i0 < core_num_tiles && num_fresh < stage_depth; ++num_fresh) {
                const Blk b = block_at(i0);
                const CsBlock g = CsBlock::load(rt::BLOCKS + num_fresh * CsBlock::WORDS);
                fresh_blk[num_fresh] = b;
                fresh_grp[num_fresh] = g;
                if (g.shared()) {
                    issue_row(b, num_fresh, g.t0, g.t1);
                } else {
                    issue_row(b, num_fresh, 0, x_col_tiles);
                }
                i0 += b.len;
            }
            // tile 0's plan from its ids while the slices are still on the wire
            resolve_row(0, slots_base, srcs0);
            for (uint32_t n = 0; n < num_fresh; ++n) {
                const CsBlock& g = fresh_grp[n];
                if (!g.shared()) {
                    continue;
                }
                {
                    MaybeDeviceZoneScope("cs_slice_land");
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, stage_trid(n));
                }
                *get_cb_tiles_received_ptr(cb_slice) = n + 1;  // the writer pushes the west copies
                MaybeDeviceZoneScope("cs_push");
                push_slice<tile_bytes>(
                    g,
                    me,
                    0,
                    slots_base,
                    row_bytes,
                    stride,
                    fresh_blk[n].bytes,
                    sem0,
                    noc.get_noc_id(),
                    common::NOC_TABLE);
            }
        }

        uint32_t n = 0;
        uint32_t i = 0;
        uint32_t prev_end[stage_depth];  // per slot: local tile count after the block that used it last
        for (uint32_t s = 0; s < stage_depth; ++s) {
            prev_end[s] = 0;
        }
        bool next_issued = false;  // block n's own read (n >= stage_depth) was issued during block n - 1
        while (i < core_num_tiles) {
            const Blk b = block_at(i);
            const uint32_t s = slot_of(n);
            if (n >= stage_depth && !next_issued) {
                wait_pickers(prev_end[s]);  // every picker finished the block that used this slot
                issue_row(b, s, 0, x_col_tiles);
            }
            const uint32_t slot_base = slots_base + s * row_bytes;
            for (uint32_t k = 0; k < b.len; ++k, ++i) {
                const cs::Tile t = tile_at(core_first_tile + i);
                uint32_t srcs_buf[TILE_WIDTH];
                const uint32_t* srcs = srcs0;
                if (i != 0) {
                    resolve_row(i, slot_base, srcs_buf);
                    srcs = srcs_buf;
                }
                if (k == 0) {
                    // the block's stage lands (its first tile's plan was resolved from the ids meanwhile)
                    MaybeDeviceZoneScope("cs_row_wait");
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, stage_trid(s));
                    if (n < num_fresh && fresh_grp[n].shared()) {
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem0 + s)),
                            fresh_grp[n].expect);
                        invalidate_l1_cache();
                    }
                }
                if (k == 0) {
                    // prefetch block n + 1's own read into its slot once that slot's previous block is done
                    next_issued = false;
                    if (i + b.len < core_num_tiles && n + 1 >= stage_depth && stage_depth >= 2) {
                        const uint32_t s1 = slot_of(n + 1);
                        wait_pickers(prev_end[s1]);
                        issue_row(block_at(i + b.len), s1, 0, x_col_tiles);
                        next_issued = true;
                    }
                }
                copy_block(i, t, srcs, 0);
            }
            prev_end[s] = i;
            ++n;
        }
    }
    noc_async_read_barrier();
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    dataflow_kernel_lib::set_read_trid(noc, 0);
}
