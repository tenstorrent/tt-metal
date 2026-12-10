// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf 2 / I9 (graduated from perf_experiments/few_tile_split): ROW-BAND units (named CT arg bands > 1; see
// gather_reader.cpp). Per unit (one band of an output tile) the writer zeroes the band's padding rows (if any), picks
// its range of the band's 2 * nb face rows, and writes only rows [r0, w1) of the tile (<= 4 pieces, contiguous ones
// merged: a 16-row band is ONE write of faces 2h / 2h + 1). bands = 1 compiles to the op's writer exactly.
//
// Perf 2 / I6 (graduated from perf_experiments/group_shared_stage): split pushes of the group-shared stage
// (gather_group_share.hpp): the writer (BRISC, NoC1, otherwise idle until the stage lands) pushes this core's landed
// slice to the peers whose route is shorter on NoC1, after the reader's local "slice landed" flag, before anything else
// (no remote wait first: deadlock-free).
//
// Perf 1 (graduated from perf_experiments/pick_loop): the op's gather_writer.cpp + more pickers per output tile.
// Changes vs the op:
//   - the writer picks face rows [cum1 * 2vr / 256, cum2 * 2vr / 256) of each tile (pick_rows);
//   - with num_trisc > 0, before it releases the tile's cb_idx page and writes the tile, it waits until every TRISC
//     picker has published the tile done (CB cb_done0 + t's tiles_received stream register, reset every launch); the
//     cb_idx pop moves after that wait (the TRISCs read the index page until then).
//
// aten_gather / gather (R2) — WRITER (BRISC, NoC1) of the three gather regimes (gather_common.hpp).
//
// Per block: wait for the block's cb_stage page (the reader staged it), pop it after the block's last tile.
// Per output tile (pick_block's second half + store_tiles_block):
//   - the tile's cb_out page is the front page (every earlier page was popped): zero its padding rows (rows vr..31,
//     NoC zero writes, <= 3 ranges, only when the output tile row is partial) and pick this RISC's range of the
//     tile's face rows (pick_rows) from the tile's cb_idx page while the reader (and, Perf 1, the three TRISCs) pick
//     theirs (disjoint bytes; no picker touches the padding rows); wait for the TRISCs' done counters, then pop the
//     cb_idx page;
//   - wait for the reader's push of the page (its half done), wait the zeros, write the tile whole in one packet, and
//     pop it once the write has left L1 (flush, not a barrier). One write barrier ends the kernel.
// Sparse writes (R5, host knob GA_SPARSE_WRITES; every output tile has the same vr <= 16 valid rows): the padding rows
// of every output tile are written to DRAM straight from one zeroed source (the padding rows of cb_out's first page,
// which no pick ever writes) while the block's stage is still in flight (phase A: the writer is otherwise idle), and
// per tile only its valid rows are written after the picks (2 writes); no per-tile zeroing.
// Bits never pass a float path (RISC loads / stores of whole elements; NoC zero writes; NoC tile writes).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "gather_common.hpp"
#include "gather_group_share.hpp"
#include "aten_gather_args.hpp"

using namespace gather;

void kernel_main() {
    namespace ct = ::aten_gather::gather_staged::writer_ct;
    namespace common = ::aten_gather::gather_staged::writer_common;
    namespace rt = ::aten_gather::gather_staged::writer_rt;
    // ---- compile-time args ----
    constexpr uint32_t regime = get_compile_time_arg_val(ct::REGIME);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(ct::CB_IDX);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::CB_STAGE);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr bool writer_picks = get_compile_time_arg_val(ct::WRITER_PICKS) != 0;
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t landing_align = get_compile_time_arg_val(ct::LANDING_ALIGN);
    constexpr bool compact = get_compile_time_arg_val(ct::COMPACT) != 0;
    constexpr uint32_t pick_batch = get_compile_time_arg_val(ct::PICK_BATCH);  // elements per pick batch (knob)
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);    // valid columns of the last tile col
    constexpr bool sparse_writes = get_compile_time_arg_val(ct::SPARSE_WRITES) != 0;
    constexpr uint32_t out_depth = get_compile_time_arg_val(ct::OUT_DEPTH);      // cb_out pages
    constexpr uint32_t gate_sem_id = get_compile_time_arg_val(ct::GATE_SEM_ID);  // sparse writes: the padding gate
    // Perf 1 / I4 (pick_loop): more pickers
    constexpr uint32_t cum1 = get_compile_time_arg_val(ct::CUM1);  // this RISC picks face rows [cum1, cum2) 2vr/256
    constexpr uint32_t cum2 = get_compile_time_arg_val(ct::CUM2);
    constexpr uint32_t num_trisc = get_compile_time_arg_val(ct::NUM_TRISC);
    constexpr uint32_t cb_done0 = get_compile_time_arg_val(ct::CB_DONE0);  // TRISC t's tiles_received = its tiles done
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    // I9 row bands (named CT args)
    namespace named = ::aten_gather::named;
    constexpr uint32_t bands = get_named_compile_time_arg_val(named::BANDS);
    constexpr uint32_t br = get_named_compile_time_arg_val(named::BAND_ROWS);
    static_assert(bands == 1 || !sparse_writes, "sparse writes keep whole tiles");

    static_assert(regime <= REGIME_OUTER);
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE, "one packet per output tile");

    // ---- runtime args ----
    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const Geometry g = Geometry::load_split(rt::GEOMETRY, common::GEOMETRY_SHARED);
    if (g.core_num == 0) {
        return;
    }

    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const Noc noc;  // NoC1
    const uint32_t end = g.core_first + g.core_num;

    // ---- I6 split pushes (gs_share.hpp): this core's shared slices to its NoC1 peers ----
    constexpr bool gs_share = get_named_compile_time_arg_val(named::GS_SHARE) != 0;
    if constexpr (gs_share) {
        constexpr uint32_t gs_sem0 = get_named_compile_time_arg_val(named::GS_SEM0);
        constexpr uint32_t gs_landed0 = get_named_compile_time_arg_val(named::GS_LANDED0);
        constexpr uint32_t stage_page_bytes = get_named_compile_time_arg_val(named::GS_STAGE_PAGE_BYTES);
        const uint32_t me = get_arg_val<uint32_t>(rt::GS_ME);
        const uint32_t stage_base = get_read_ptr(cb_stage);  // fresh CB: the slot ring's base
        for (uint32_t j = 0; j < ::aten_gather::GS_BLOCKS; ++j) {
            const GsBlock gb = GsBlock::load(rt::GS_BLOCK0 + GsBlock::WORDS * j);
            if (!gb.shared()) {
                continue;
            }
            {
                MaybeDeviceZoneScope("gs_w_landed_wait");  // the reader's slice of slot j landed
                volatile tt_l1_ptr uint32_t* landed =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gs_landed0 + j));
                do {
                    invalidate_l1_cache();
                } while (*landed == 0);
            }
            MaybeDeviceZoneScope("gs_w_push");
            gs_push_slice<1>(
                noc,
                gb,
                me,
                stage_base + j * stage_page_bytes,
                stage_base,
                stage_page_bytes,
                gs_sem0,
                common::NOC_TABLE);
        }
    }

    // ---- sparse writes (Perf 1 I3 form): every cb_out page's padding rows are zeroed once, so a tile's valid rows
    // leave as ONE span [0, kept) = face 0 whole + face 1 rows < vr (the picks never write rows >= vr) and its padding
    // as ONE write [kept, tile_bytes) from page 0 (faces 2 / 3 and face 1 rows >= vr: never picked) — 1 + 1 writes per
    // tile instead of 2 + 2 (topp_sort 79.5 -> 75.9 us with the form alone, 72.3 with the gate below) ----
    [[maybe_unused]] const uint32_t vr_all = valid_rows(g, 0);  // uniform: the host admits out_rows <= 16 only
    [[maybe_unused]] const uint32_t kept = face_bytes + vr_all * face_row_bytes;
    [[maybe_unused]] const uint32_t zero_src = get_read_ptr(cb_out);
    [[maybe_unused]] uint32_t padded = 0;  // this core's tiles whose padding writes are issued
    auto write_padding = [&]() {
        const uint32_t u = g.core_first + padded++;
        const uint32_t key = u / g.inner;
        const uint32_t page = out_page<regime>(g, key, u - key * g.inner);
        noc_async_write<tile_bytes>(zero_src + kept, out_acc.get_noc_addr(page, kept), tile_bytes - kept);
    };
    if constexpr (sparse_writes) {
        {
            MaybeDeviceZoneScope("ga_w_zero_src");  // every cb_out page's padding rows zeroed once
            for (uint32_t p = 0; p < out_depth; ++p) {
                row_gather::zero_padding_rows<face_row_bytes, face_bytes>(noc, zero_src + p * tile_bytes, vr_all);
            }
            noc.write_zeros_l1_barrier();
        }
        // the padding gate (Perf 1 I3): the padding stream starts only once this core's first-stage reads have landed
        // (the reader sets the flag), so the stage's reads are not queued behind 18.8 MB of zeros at the DRAM banks
        // (topp_sort: the stage landed at ~77k cycles under the flood; measured 75.9 -> 72.3 us)
        MaybeDeviceZoneScope("ga_w_gate");
        volatile tt_l1_ptr uint32_t* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(gate_sem_id));
        do {
            invalidate_l1_cache();
        } while (*gate == 0);
    }

    // I9: rows [w0, w1) of the tile at L1 `page` -> the same rows of output page `dst_page` (or NoC zeros on the page
    // when zero): per tile half the face 2h / 2h + 1 runs of rows j0..j1-1, contiguous runs merged into one transfer
    auto row_pieces = [&](uint32_t w0, uint32_t w1, auto&& emit) {
        uint32_t off = 0, len = 0;  // the pending run
        for (uint32_t h = w0 >> 4; h < 2 && h * FACE_HEIGHT < w1; ++h) {
            const uint32_t j0 = w0 > h * FACE_HEIGHT ? w0 - h * FACE_HEIGHT : 0;
            const uint32_t j1 = w1 - h * FACE_HEIGHT < FACE_HEIGHT ? w1 - h * FACE_HEIGHT : FACE_HEIGHT;
            for (uint32_t f = 2 * h; f < 2 * h + 2; ++f) {
                const uint32_t o = f * face_bytes + j0 * face_row_bytes;
                const uint32_t n = (j1 - j0) * face_row_bytes;
                if (len != 0 && off + len == o) {
                    len += n;
                } else {
                    if (len != 0) {
                        emit(off, len);
                    }
                    off = o;
                    len = n;
                }
            }
        }
        if (len != 0) {
            emit(off, len);
        }
    };

    uint32_t k = 0;  // output tiles of this core so far
    for (uint32_t u = g.core_first; u < end;) {
        const Block b = block_at(g, u, end);
        const uint32_t bkey = b.key / bands;  // I9: the block's real key and band
        const uint32_t band = b.key - bkey * bands;
        if constexpr (sparse_writes) {  // phase A: write padding while the stage is not in yet
            MaybeDeviceZoneScope("ga_w_padding_phase_a");
            while (padded < g.core_num && !cb_pages_available_at_front(cb_stage, 1)) {
                write_padding();
            }
        }
        {
            MaybeDeviceZoneScope("ga_w_stage_wait");  // starved on the reader's stage
            cb_wait_front(cb_stage, 1);
        }
        invalidate_l1_cache();  // the stage was written by the NoC: drop stale lines of this RISC's L1 cache
        const uint32_t vr_block = valid_rows(g, tile_row<regime>(g, bkey, b.i0));
        const StageView sv =
            stage_view<regime, elem_bytes, face_row_bytes, face_bytes, tile_bytes, landing_align, compact>(
                get_read_ptr(cb_stage), vr_block, g.x_col_tiles);

        for (uint32_t t = 0; t < b.len; ++t) {
            const uint32_t i = b.i0 + t;
            const uint32_t vr = valid_rows(g, tile_row<regime>(g, bkey, i));
            const Band bd = band_rows<bands, br>(vr, band);
            const uint32_t page = get_read_ptr(cb_out);  // this tile's page: the reader fills faces 0 / 2
            // I9: the band's padding rows [max(vr, r0), w1) (bands = 1: rows vr..31, the op's zeroing)
            const uint32_t z0 = vr > bd.r0 ? vr : bd.r0;
            const bool zeros = !sparse_writes && z0 < bd.w1;
            if constexpr (bands == 1) {
                if (!sparse_writes && vr < TILE_HEIGHT) {
                    row_gather::zero_padding_rows<face_row_bytes, face_bytes>(noc, page, vr);
                }
            } else if (zeros) {
                const CoreLocalMem<uint32_t> zdst(page);
                row_pieces(z0, bd.w1, [&](uint32_t off, uint32_t len) {
                    noc.async_write_zeros(zdst, len, {.offset_bytes = off});
                });
            }
            cb_wait_front(cb_idx, 1);
            if constexpr (writer_picks) {
                MaybeDeviceZoneScope("ga_w_pick");  // this RISC's picks of the tile (pure RISC work)
                invalidate_l1_cache();              // the index tile was written by the NoC
                pick_rows<
                    regime,
                    elem_bytes,
                    face_row_bytes,
                    face_bytes,
                    tile_bytes,
                    compact,
                    ids_face_row_bytes,
                    ids_face_bytes,
                    pick_batch,
                    last_cols>(
                    get_read_ptr(cb_idx),
                    page,
                    sv,
                    bd.nb,
                    picker_bound(cum1, bd.nb),
                    picker_bound(cum2, bd.nb),
                    g.last,
                    gather::tile_cols<last_cols>(tile_col<regime>(g, bkey, i), g.out_col_tiles),
                    bd.r0);
            }
            if constexpr (num_trisc > 0) {
                MaybeDeviceZoneScope("ga_w_trisc_wait");  // every TRISC picker's faces of tile k are in
                for (uint32_t t = 0; t < num_trisc; ++t) {
                    while (!counter_reached(get_cb_tiles_received_ptr(cb_done0 + t), k + 1)) {
                    }
                }
            }
            cb_pop_front(cb_idx, 1);
            ++k;
            MaybeDeviceZoneScope("ga_w_out");  // wait for the reader's faces, then this tile's writes + flush
            cb_wait_front(cb_out, 1);          // the reader's faces are in
            if constexpr (bands > 1) {         // I9: rows [r0, w1) of the tile
                if (zeros) {
                    noc.write_zeros_l1_barrier();
                }
                const uint64_t dst = out_acc.get_noc_addr(out_page<regime>(g, bkey, i));
                row_pieces(bd.r0, bd.w1, [&](uint32_t off, uint32_t len) {
                    noc_async_write<tile_bytes>(page + off, dst + off, len);
                });
            } else if constexpr (sparse_writes) {
                noc_async_write<tile_bytes>(page, out_acc.get_noc_addr(out_page<regime>(g, b.key, i)), kept);
                if (padded < g.core_num) {
                    write_padding();  // keep the padding stream going behind the picks
                }
            } else {
                if (vr < TILE_HEIGHT) {
                    noc.write_zeros_l1_barrier();
                }
                noc_async_write<tile_bytes>(page, out_acc.get_noc_addr(out_page<regime>(g, bkey, i)), tile_bytes);
            }
            noc_async_writes_flushed();  // the page's bytes have left L1: the reader may refill it
            cb_pop_front(cb_out, 1);
        }
        cb_pop_front(cb_stage, 1);
        u += b.len;
    }
    MaybeDeviceZoneScope("ga_w_drain");  // the rest of the padding stream + the final write barrier
    if constexpr (sparse_writes) {
        while (padded < g.core_num) {
            write_padding();
        }
    }
    noc_async_write_barrier();
    if constexpr (gs_share) {
        noc_async_atomic_barrier();  // the peers' slot counts' increments
    }
}
