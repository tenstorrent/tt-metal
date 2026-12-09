// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Perf 2 / I7 (graduated from perf_experiments/col_select_pickers) — WRITER (BRISC, NoC1) of col_select.
//
// Row mode: first pushes this core's slices of its group-shared fresh blocks to the west peers (NoC1;
// col_select_share.hpp), each once the reader published the slice landed (cb_slice's tiles_received stream counter).
// Per output tile k of this core:
//   - writer_picks: wait the reader's ready count (cb_ready >= k + 1: sources landed, plan written, page reserved),
//     invalidate the L1 cache, copy units [cum1, cum2) (col_select_pick.hpp), publish its done count (cb_done0 + 3 = k
//     + 1);
//   - partial tile: NoC zeros of the padding rows / the all-padding face column (disjoint 16-B words from every unit);
//     the units' owners zero their partial face-row tails;
//   - wait the TRISC pickers' done counts (cb_done0 + t >= k + 1) and the reader's push (its units), then write the
//     whole tile in one packet, flush, pop.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "row_gather_common.hpp"
#include "col_select_pick.hpp"
#include "col_select_share.hpp"
#include "aten_gather_args.hpp"

using namespace row_gather;

void kernel_main() {
    namespace ct = ::aten_gather::col_select::writer_ct;
    namespace common = ::aten_gather::col_select::writer_common;
    namespace rt = ::aten_gather::col_select::writer_rt;
    namespace stage = ::aten_gather::col_select::stage;
    constexpr uint32_t cb_out = get_compile_time_arg_val(ct::CB_OUT);
    constexpr uint32_t face_row_bytes = get_compile_time_arg_val(ct::FACE_ROW_BYTES);
    constexpr uint32_t face_bytes = get_compile_time_arg_val(ct::FACE_BYTES);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(ct::TILE_BYTES);
    constexpr uint32_t last_cols = get_compile_time_arg_val(ct::LAST_COLS);
    constexpr uint32_t elem_bytes = get_compile_time_arg_val(ct::ELEM_BYTES);
    constexpr uint32_t cb_plan = get_compile_time_arg_val(ct::CB_PLAN);
    constexpr uint32_t plan_depth = get_compile_time_arg_val(ct::PLAN_DEPTH);
    constexpr uint32_t num_trisc = get_compile_time_arg_val(ct::NUM_TRISC);
    constexpr uint32_t writer_picks = get_compile_time_arg_val(ct::WRITER_PICKS);
    constexpr uint32_t cum1 = get_compile_time_arg_val(ct::CUM1);
    constexpr uint32_t cum2 = get_compile_time_arg_val(ct::CUM2);
    constexpr uint32_t cb_ready = get_compile_time_arg_val(ct::CB_READY);
    constexpr uint32_t cb_done0 = get_compile_time_arg_val(ct::CB_DONE0);
    constexpr uint32_t stage_mode = get_compile_time_arg_val(ct::STAGE_MODE);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(ct::CB_STAGE);
    constexpr uint32_t stage_depth = get_compile_time_arg_val(ct::STAGE_DEPTH);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(ct::ROW_BYTES);
    constexpr uint32_t cb_slice = get_compile_time_arg_val(ct::CB_SLICE);
    constexpr uint32_t sem0 = get_compile_time_arg_val(ct::SEM0);
    constexpr uint32_t rsplit = get_compile_time_arg_val(ct::RSPLIT);
    constexpr auto out_args = TensorAccessorArgs<ct::COUNT>();
    static_assert(last_cols >= 1 && last_cols <= TILE_WIDTH && face_row_bytes == FACE_WIDTH * elem_bytes);
    static_assert(tile_bytes <= NOC_MAX_BURST_SIZE, "one packet per output tile");

    const uint32_t out_addr = get_common_arg_val<uint32_t>(common::OUT_ADDR);
    const uint32_t tensor_rows = get_common_arg_val<uint32_t>(common::TENSOR_ROWS);
    const uint32_t tensor_row_tiles = get_common_arg_val<uint32_t>(common::TENSOR_ROW_TILES);
    const uint32_t out_col_tiles = get_common_arg_val<uint32_t>(common::OUT_COL_TILES);
    const uint32_t core_first_tile = get_arg_val<uint32_t>(rt::FIRST_TILE);
    const uint32_t core_num_tiles = get_arg_val<uint32_t>(rt::NUM_TILES);
    const uint32_t num_ids = get_common_arg_val<uint32_t>(common::NUM_IDS);
    const uint32_t me = get_arg_val<uint32_t>(rt::ME);  // row mode: walk position; CsBlock words from rt::BLOCKS

    if (core_num_tiles == 0) {
        return;
    }

    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const Noc noc;  // NoC1
    auto tile_at = [&](uint32_t u) {
        return cs::tile_at<rsplit>(u, out_col_tiles, tensor_row_tiles, tensor_rows, num_ids);
    };
    // the unit's padding inside its region (rsplit 1: the tile; 2: faces 2h, 2h + 1) with NoC zeros — padding face
    // rows and the all-padding face column (cols <= 16): 16-B words no picker stores into
    auto zero_unit_padding = [&](uint32_t page, const cs::Tile& t) {
        if constexpr (rsplit == 1) {
            zero_padding_rows<face_row_bytes, face_bytes>(noc, page, t.rows);
            if (t.cols <= FACE_WIDTH) {
                zero_padding_face_column<face_row_bytes, face_bytes>(noc, page, t.rows);
            }
        } else {
            const CoreLocalMem<uint32_t> dst(page);
            const uint32_t base = t.r0 != 0 ? 2 * face_bytes : 0;
            const uint32_t kept = t.rows * face_row_bytes;
            if (t.rows < FACE_HEIGHT) {
                noc.async_write_zeros(dst, face_bytes - kept, {.offset_bytes = base + kept});
                noc.async_write_zeros(dst, face_bytes - kept, {.offset_bytes = base + face_bytes + kept});
            }
            if (t.cols <= FACE_WIDTH && kept != 0) {
                noc.async_write_zeros(dst, kept, {.offset_bytes = base + face_bytes});
            }
        }
    };
    auto unit_partial = [](const cs::Tile& t) {
        return t.rows < (rsplit == 1 ? TILE_HEIGHT : FACE_HEIGHT) || t.cols <= FACE_WIDTH;
    };

    if constexpr (stage_mode == stage::ROW) {
        const uint32_t stage_base = get_read_ptr(cb_stage);
        uint32_t i0 = 0;
        for (uint32_t n = 0; n < stage_depth && i0 < core_num_tiles; ++n) {
            const cs::Tile t = tile_at(core_first_tile + i0);
            const uint32_t to_row_end = out_col_tiles - t.col_tile;
            const uint32_t to_end = core_num_tiles - i0;
            i0 += to_row_end < to_end ? to_row_end : to_end;
            const CsBlock g = CsBlock::load(rt::BLOCKS + n * CsBlock::WORDS);
            if (!g.shared()) {
                continue;
            }
            {
                MaybeDeviceZoneScope("cs_w_slice_wait");
                while (!cs::counter_reached(get_cb_tiles_received_ptr(cb_slice), n + 1)) {
                }
            }
            MaybeDeviceZoneScope("cs_w_push");
            push_slice<tile_bytes>(
                g,
                me,
                1,
                stage_base,
                row_bytes,
                rsplit == 1 ? tile_bytes : 2 * face_bytes,
                cs::read_len<face_row_bytes, face_bytes, tile_bytes>(t),
                sem0,
                noc.get_noc_id(),
                common::NOC_TABLE);
        }
    }

    const uint32_t plan_base = get_read_ptr(cb_plan);
    for (uint32_t k = 0; k < core_num_tiles; ++k) {
        const cs::Tile t = tile_at(core_first_tile + k);
        const uint32_t page = get_read_ptr(cb_out);  // tile k's page (the read pointer moves only on pop)
        const bool partial = unit_partial(t);
        if constexpr (writer_picks) {
            {
                MaybeDeviceZoneScope("cs_w_wait");
                while (!cs::counter_reached(get_cb_tiles_received_ptr(cb_ready), k + 1)) {
                }
                invalidate_l1_cache();  // NoC-written sources, reader-written plan
            }
            {
                MaybeDeviceZoneScope("cs_w_pick");
                const uint32_t nu = cs::num_units(t);
                cs::pick_units<elem_bytes, face_row_bytes, face_bytes>(
                    plan_base + (k % plan_depth) * cs::PLAN_BYTES,
                    page,
                    t,
                    cs::picker_bound(cum1, nu),
                    cs::picker_bound(cum2, nu));
                asm volatile("fence" ::: "memory");
                *get_cb_tiles_received_ptr(cb_done0 + 3) = k + 1;
            }
            if (partial) {
                zero_unit_padding(page, t);
            }
        }
        {
            MaybeDeviceZoneScope("cs_w_others");
            if constexpr (num_trisc > 0) {
                for (uint32_t tr = 0; tr < num_trisc; ++tr) {
                    while (!cs::counter_reached(get_cb_tiles_received_ptr(cb_done0 + tr), k + 1)) {
                    }
                }
            }
            cb_wait_front(cb_out, 1);  // the reader's units are in
        }
        MaybeDeviceZoneScope("cs_w_write");
        if constexpr (!writer_picks) {
            if (partial) {
                zero_unit_padding(page, t);
            }
        }
        if (partial) {
            noc.write_zeros_l1_barrier();
        }
        if constexpr (rsplit == 1) {
            noc_async_write<tile_bytes>(page, out_acc.get_noc_addr(t.page), tile_bytes);
        } else {
            const uint32_t off = t.r0 != 0 ? 2 * face_bytes : 0;  // this half's two faces: contiguous in the page
            noc_async_write<tile_bytes>(page + off, out_acc.get_noc_addr(t.page, off), 2 * face_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, 1);
    }
    MaybeDeviceZoneScope("cs_w_drain");
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
