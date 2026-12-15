// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router scores, reader. Units u = (head h, expert group g, row tile r), (h, g)-major, dealt in contiguous ranges
// over the cores. Per (h, g) once: the group's gate pieces (kGatePieces x d_tiles x group_tiles, CB position
// (j * d_tiles + c) * group_tiles + e; gate [H, kGatePieces * d, E] page ((h * kGatePieces + j) * d_tiles + c) *
// expert_tiles + g * group_tiles + e) and its bias tiles; per unit the row tile's d_tiles x tiles.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_router_split.hpp"
#include "moe_router_fused_select.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_gate = get_named_compile_time_arg_val("cb_gate");
    constexpr uint32_t cb_bias = get_named_compile_time_arg_val("cb_bias");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t d_tiles = get_named_compile_time_arg_val("d_tiles");
    constexpr uint32_t expert_tiles = get_named_compile_time_arg_val("expert_tiles");
    constexpr uint32_t group_tiles = get_named_compile_time_arg_val("group_tiles");
    constexpr uint32_t row_tiles = get_named_compile_time_arg_val("row_tiles");
    constexpr uint32_t num_units = get_named_compile_time_arg_val("num_units");
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    // the fused router (units = tile-rows): tile-rows >= pack_rest_units also packed into rest (moe_pack_rows'
    // layout, from its page 0); 0: off (rest is then x, not written)
    constexpr uint32_t pack_rest_units = get_named_compile_time_arg_val("pack_rest_units");
    constexpr auto rest_args = TensorAccessorArgs<bias_args.next_compile_time_args_offset()>();
    // the fused router with split selection: this RISC selects rows 0-15 of each unit (writer_moe_router_fused.cpp)
    constexpr bool split_select = get_named_compile_time_arg_val("split_select") != 0;
    constexpr uint32_t sem_reserved = get_named_compile_time_arg_val("sem_reserved");
    constexpr uint32_t sem_selected = get_named_compile_time_arg_val("sem_selected");
    constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
    constexpr uint32_t cb_biased = get_named_compile_time_arg_val("cb_biased");
    constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
    constexpr uint32_t cb_staging = get_named_compile_time_arg_val("cb_staging");
    constexpr uint32_t ids_offset = get_named_compile_time_arg_val("ids_offset");
    constexpr uint32_t score_buffers = get_named_compile_time_arg_val("score_buffers");
    constexpr uint32_t sel_top_k = get_named_compile_time_arg_val("top_k");
    constexpr uint32_t sel_experts = get_named_compile_time_arg_val("num_experts");
    constexpr uint32_t rows_per_head = get_named_compile_time_arg_val("rows_per_head");
    constexpr uint32_t column_heads = get_named_compile_time_arg_val("column_heads");
    // (writer_moe_router_fused.cpp: the group maxima narrow the scan; the L0 data cache on during it)
    constexpr bool group_max = get_named_compile_time_arg_val("group_max") != 0;
    constexpr bool select_cache = get_named_compile_time_arg_val("select_cache") != 0;
    constexpr uint32_t cb_gmax = get_named_compile_time_arg_val("cb_gmax");

    constexpr uint32_t NG = moe_router::kGatePieces;
    constexpr uint32_t GATE_TILES = NG * d_tiles * group_tiles;
    constexpr uint32_t groups = expert_tiles / group_tiles;

    Noc noc;
    CircularBuffer cbx(cb_x), cbg(cb_gate), cbb(cb_bias), cbs(cb_scaler);
    const uint32_t x_page = cbx.get_tile_size();
    const uint32_t gate_page = cbg.get_tile_size();
    const uint32_t bias_page = cbb.get_tile_size();
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), x_page);
    const auto gate_acc = TensorAccessor(gate_args, get_common_arg_val<uint32_t>(1), gate_page);
    const auto bias_acc = TensorAccessor(bias_args, get_common_arg_val<uint32_t>(2), bias_page);
    const auto rest_acc = TensorAccessor(rest_args, get_common_arg_val<uint32_t>(3), 2048);
    uint32_t staging_l1 = 0;
    if constexpr (pack_rest_units > 0) {
        staging_l1 = CircularBuffer(get_named_compile_time_arg_val("cb_pack")).get_write_ptr();
    }

    // the compute kernel's row-max reduce scaler: one bf16 tile of 1.0
    cbs.reserve_back(1);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbs.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = 0x3F803F80u;
    }
    asm volatile("fence" ::: "memory");
    cbs.push_back(1);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    constexpr uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    // split selection: rows 0-15 of the core's m-th unit, once the writer has reserved its selected tiles (its scores
    // are then in front of the score CBs: slot m % score_buffers)
    const auto select_half = [&](uint32_t m) {
        const uint32_t u = start + m;
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_reserved)), m + 1);
        invalidate_l1_cache();
        constexpr uint32_t UNIT_BYTES = expert_tiles * 4096;
        const uint32_t slot = (m % score_buffers) * UNIT_BYTES;
        const uint32_t* scores = reinterpret_cast<const uint32_t*>(CircularBuffer(cb_scores).get_read_ptr() + slot);
        const uint32_t* biased = reinterpret_cast<const uint32_t*>(CircularBuffer(cb_biased).get_read_ptr() + slot);
        auto* selected = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CircularBuffer(cb_selected).get_write_ptr());
        auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
            CircularBuffer(cb_staging).get_write_ptr() + ids_offset + (m % 2) * 32 * 16 * 4);
        const uint32_t t0 = (u % row_tiles) * 32;
        const uint32_t valid = rows_per_head <= t0 ? 0u : (rows_per_head - t0 < 32 ? rows_per_head - t0 : 32u);
        // the group maxima: a tile per unit, slot m % score_buffers (the writer waited for it before signalling)
        const uint32_t* gmax =
            group_max ? reinterpret_cast<const uint32_t*>(
                            CircularBuffer(cb_gmax).get_read_ptr() + (m % score_buffers) * 4096)
                      : nullptr;
        if constexpr (select_cache) {
            moe_fused_select::l0_cache_on();
        }
        moe_fused_select::select_rows<expert_tiles, sel_top_k>(
            scores, biased, 0, 16, valid, (u / row_tiles) * sel_experts, selected, ids, gmax);
        if constexpr (select_cache) {
            moe_fused_select::l0_cache_off();
        }
        asm volatile("fence" ::: "memory");
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_selected)), m + 1);
        asm volatile("fence" ::: "memory");
    };

    uint32_t current = 0xFFFFFFFFu;
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t key = u / row_tiles;
        const uint32_t r = u - key * row_tiles;
        const uint32_t h = key / groups;
        const uint32_t g = key - h * groups;
        if (key != current) {
            cbg.reserve_back(GATE_TILES);  // (after the compute kernel released the previous group)
            for (uint32_t j = 0; j < NG; ++j) {
                for (uint32_t c = 0; c < d_tiles; ++c) {
                    const uint32_t page = ((h * NG + j) * d_tiles + c) * expert_tiles + g * group_tiles;
                    for (uint32_t e = 0; e < group_tiles; ++e) {
                        noc.async_read(
                            gate_acc,
                            cbg,
                            gate_page,
                            {.page_id = page + e},
                            {.offset_bytes = ((j * d_tiles + c) * group_tiles + e) * gate_page});
                    }
                }
            }
            cbb.reserve_back(group_tiles);
            for (uint32_t e = 0; e < group_tiles; ++e) {
                noc.async_read(
                    bias_acc,
                    cbb,
                    bias_page,
                    {.page_id = h * expert_tiles + g * group_tiles + e},
                    {.offset_bytes = e * bias_page});
            }
            noc.async_read_barrier();
            cbg.push_back(GATE_TILES);
            cbb.push_back(group_tiles);
            current = key;
        }
        cbx.reserve_back(d_tiles);
        // x [heads, T, d], or (column_heads) [1, T, heads * d]: row tile r of head h at tile column h * d_tiles
        const uint32_t x_tile0 =
            column_heads > 0 ? (r * column_heads + h) * d_tiles : (h * row_tiles + r) * d_tiles;
        for (uint32_t c = 0; c < d_tiles; ++c) {
            noc.async_read(x_acc, cbx, x_page, {.page_id = x_tile0 + c}, {.offset_bytes = c * x_page});
        }
        noc.async_read_barrier();
        if constexpr (pack_rest_units > 0) {
            // tile-row t = h * row_tiles + r: moe_pack_rows' pages (rows row-major, 1024 / d rows per 2 KB page)
            const uint32_t t = h * row_tiles + r;
            if (t >= pack_rest_units) {
                noc.async_write_barrier();  // the previous tile-row's pages have left the staging
                invalidate_l1_cache();      // Blackhole: drop cached lines of the slot the NoC just filled
                const uint32_t* src = reinterpret_cast<const uint32_t*>(cbx.get_write_ptr());
                uint32_t* dst = reinterpret_cast<uint32_t*>(staging_l1);
                constexpr uint32_t ROW_WORDS = d_tiles * 16;
                for (uint32_t rr = 0; rr < 32; ++rr) {
                    const uint32_t face_row = (rr >> 4) * 256 + (rr & 15) * 8;
                    uint32_t* d = dst + rr * ROW_WORDS;
                    for (uint32_t c = 0; c < d_tiles; ++c) {
                        const uint32_t* s = src + c * 512 + face_row;
#pragma GCC unroll 8
                        for (uint32_t w = 0; w < 8; ++w) {
                            d[c * 16 + w] = s[w];
                            d[c * 16 + 8 + w] = s[128 + w];
                        }
                    }
                }
                asm volatile("fence" ::: "memory");  // the copies reach L1 before the NoC reads them
                for (uint32_t p = 0; p < d_tiles; ++p) {
                    noc.async_write(
                        CoreLocalMem<uint32_t>(staging_l1 + p * 2048),
                        rest_acc,
                        2048,
                        {},
                        {.page_id = (t - pack_rest_units) * d_tiles + p});
                }
            }
        }
        cbx.push_back(d_tiles);
        if constexpr (split_select) {
            if (u > start) {
                select_half(u - 1 - start);
            }
        }
    }
    if constexpr (split_select) {
        if (count > 0) {
            select_half(count - 1);
        }
    }
    noc.async_write_barrier();
}
