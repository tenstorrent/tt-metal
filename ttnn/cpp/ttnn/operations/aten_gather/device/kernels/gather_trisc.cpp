// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf 2 / I9 (graduated from perf_experiments/few_tile_split): row-band units (CT args bands / band_rows; see
// gather_reader.cpp): each TRISC picks its range of the unit's band's 2 * nb face rows.
//
// Perf 1 (graduated from perf_experiments/pick_loop): the three TRISCs as extra pickers of the gather regimes
// (gather_pick.hpp).
//
// No LLK call and no Tensix instruction: each TRISC is used as a plain RISC-V core that copies elements with
// whole-element loads / stores (bits never pass a float path), exactly like the data-movement RISCs' pick_block. It
// walks the same blocks / tiles as gather_reader / gather_writer (same Geometry RT args) and, per output tile k of this
// core:
//   wait  until the reader published tile k ready (CB cb_ready's tiles_received stream register >= k + 1: the block's
//         stage and the tile's index landed, its cb_out page reserved), then fence (this RISC's L1 cache: the stage and
//         index were written by the NoC);
//   pick  its face-row range [cum[p], cum[p + 1]) * 2vr / 256 (picker p = 2 + TRISC id) into the tile's cb_out page;
//   done  fence (the picks' stores land), then CB cb_done0 + id's tiles_received = k + 1 (the writer waits for all
//   three
//         before it releases the tile's index page and writes the tile).
// The stream registers are reset by firmware on every launch, so no stale count from an earlier program passes a wait.
// CB page addresses: the slot rings advance one page per tile / block from each CB's base (as the reader's and
// writer's get_write_ptr / get_read_ptr do); the bases come from get_tile_address (the unpack TRISC mails them to math
// / pack, which have no CB interface).
//
// Helper bypass (justification, measured — Perf 1 I4: attn_topk bf16 10070 -> 6864 ns, sort_values 23811 -> 17994,
// smaller_index 8542 -> 5538; the verifier's helper-usage pass must not "fix" it back): no kernel_lib / compute-API
// helper copies single elements, and the compute-API CB calls are thread-specific (cb_wait_front / cb_pop_front compile
// only on unpack, cb_reserve_back / cb_push_back only on pack, and the math thread has no CB interface at all), so the
// three TRISC pickers cannot share one CB handshake: they sync on the CB stream counters directly
// (get_cb_tiles_received_ptr; reset by TRISC0 firmware every launch) and take the CB bases from get_tile_address.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/cb_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "gather_pick.hpp"
#include "aten_gather_args.hpp"

#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

using namespace gather;

void kernel_main() {
    namespace ct = ::aten_gather::gather_staged::trisc_ct;
    namespace common = ::aten_gather::gather_staged::trisc_common;
    namespace rt = ::aten_gather::gather_staged::trisc_rt;
    constexpr uint32_t regime = get_compile_time_arg_val(ct::REGIME);
    constexpr uint32_t cb_idx = get_compile_time_arg_val(ct::CB_IDX);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::CB_STAGE);
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t idx_depth = get_compile_time_arg_val(ct::IDX_DEPTH);
    constexpr uint32_t stage_depth = get_compile_time_arg_val(ct::STAGE_DEPTH);
    constexpr uint32_t out_depth = get_compile_time_arg_val(ct::OUT_DEPTH);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t ids_face_row_bytes = get_compile_time_arg_val(ct::IDS_FACE_ROW_BYTES);
    constexpr uint32_t ids_face_bytes = get_compile_time_arg_val(ct::IDS_FACE_BYTES);
    constexpr uint32_t idx_page_bytes = get_compile_time_arg_val(ct::IDX_PAGE_BYTES);
    constexpr uint32_t stage_page_bytes = get_compile_time_arg_val(ct::STAGE_PAGE_BYTES);
    constexpr uint32_t landing_align = get_compile_time_arg_val(ct::LANDING_ALIGN);
    constexpr bool compact = get_compile_time_arg_val(ct::COMPACT) != 0;
    constexpr uint32_t pick_batch = get_compile_time_arg_val(ct::PICK_BATCH);
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t cb_ready = get_compile_time_arg_val(ct::CB_READY);
    constexpr uint32_t cb_done0 = get_compile_time_arg_val(ct::CB_DONE0);
    // cumulative split points of the 5 pickers (reader 0, writer 1, TRISC0..2 = 2..4), in 1/256 of 2vr face rows
    constexpr uint32_t cum2 = get_compile_time_arg_val(ct::CUM2);
    constexpr uint32_t cum3 = get_compile_time_arg_val(ct::CUM3);
    constexpr uint32_t cum4 = get_compile_time_arg_val(ct::CUM4);
    constexpr uint32_t cum5 = get_compile_time_arg_val(ct::CUM5);
    constexpr uint32_t bands = get_compile_time_arg_val(ct::BANDS);  // I9 row bands
    constexpr uint32_t br = get_compile_time_arg_val(ct::BAND_ROWS);

#if defined(TRISC_UNPACK)
    constexpr uint32_t t = 0;
    constexpr uint32_t c_lo = cum2, c_hi = cum3;
#elif defined(TRISC_MATH)
    constexpr uint32_t t = 1;
    constexpr uint32_t c_lo = cum3, c_hi = cum4;
#else
    constexpr uint32_t t = 2;
    constexpr uint32_t c_lo = cum4, c_hi = cum5;
#endif

    // every TRISC takes part in the mailbox exchange (get_tile_address) before any early return
    const uint32_t idx_base = get_tile_address(cb_idx, 0);
    const uint32_t stage_base = get_tile_address(cb_stage, 0);
    const uint32_t out_base = get_tile_address(cb_out, 0);

    static_assert(rt::CORE_NUM == rt::CORE_FIRST + 1, "core_first, core_num");
    const Geometry g = Geometry::load_split(rt::CORE_FIRST, common::GEOMETRY_SHARED);
    if (g.core_num == 0 || c_lo == c_hi) {
        return;
    }
    volatile uint32_t* ready = get_cb_tiles_received_ptr(cb_ready);
    volatile uint32_t* done = get_cb_tiles_received_ptr(cb_done0 + t);
    const uint32_t end = g.core_first + g.core_num;
    uint32_t k = 0;  // output tiles of this core so far
    uint32_t n = 0;  // blocks of this core so far
    for (uint32_t u = g.core_first; u < end;) {
        const Block b = block_at(g, u, end);
        const uint32_t bkey = b.key / bands;  // I9: the block's real key and band
        const uint32_t band = b.key - bkey * bands;
        const uint32_t vr_block = valid_rows(g, tile_row<regime>(g, bkey, b.i0));
        const StageView sv =
            stage_view<regime, elem_bytes, face_row_bytes, face_bytes, tile_bytes, landing_align, compact>(
                stage_base + (n % stage_depth) * stage_page_bytes, vr_block, g.x_col_tiles);
        for (uint32_t i = b.i0; i < b.i0 + b.len; ++i, ++k) {
            {
                MaybeDeviceZoneScope("ga_t_wait");  // the reader's stage + index of tile k
                while (!counter_reached(ready, k + 1)) {
                }
                asm volatile("fence" ::: "memory");  // drop stale L1-cache lines (NoC-written stage / index)
            }
            const uint32_t vr = valid_rows(g, tile_row<regime>(g, bkey, i));
            const Band bd = band_rows<bands, br>(vr, band);
            const uint32_t vc = gather::tile_cols<last_cols>(tile_col<regime>(g, bkey, i), g.out_col_tiles);
            {
                MaybeDeviceZoneScope("ga_t_pick");  // this TRISC's picks of the tile (pure RISC work)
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
                    idx_base + (k % idx_depth) * idx_page_bytes,
                    out_base + (k % out_depth) * tile_bytes,
                    sv,
                    bd.nb,
                    picker_bound(c_lo, bd.nb),
                    picker_bound(c_hi, bd.nb),
                    g.last,
                    vc,
                    bd.r0);
            }
            asm volatile("fence" ::: "memory");  // the picks' stores are in L1 before the done count
            *done = k + 1;
        }
        ++n;
        u += b.len;
    }
}
