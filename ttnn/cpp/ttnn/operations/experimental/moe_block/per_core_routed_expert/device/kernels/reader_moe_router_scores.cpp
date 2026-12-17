// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router scores, reader. Units u = (head h, expert group g, row tile r), (h, g)-major, dealt in contiguous ranges
// over the cores. Per (h, g) once: the group's gate pieces (kGatePieces x d_tiles x group_tiles, CB position
// (j * d_tiles + c) * group_tiles + e; gate [H, kGatePieces * d, E] page ((h * kGatePieces + j) * d_tiles + c) *
// expert_tiles + g * group_tiles + e) and its bias tiles; per unit the row tile's d_tiles x tiles.
//
// fused (the fused router, writer_moe_router_fused.cpp; one group per head): this RISC also selects rows 0-15 of each
// unit, one unit behind its x reads.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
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
    // the row-derived words: common args rows_arg .. rows_arg + 2 (tile rows per head, rows per head, units), so one
    // program serves every row count
    constexpr uint32_t rows_arg = get_named_compile_time_arg_val("rows_arg");
    const uint32_t row_tiles = get_common_arg_val<uint32_t>(rows_arg);
    const uint32_t num_units = get_common_arg_val<uint32_t>(rows_arg + 2);
    constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
    constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");

    constexpr auto x_args = TensorAccessorArgs<0>();
    constexpr auto gate_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto bias_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    // the fused router's selection (the arguments below are unused without it)
    constexpr bool fused = get_named_compile_time_arg_val("fused") != 0;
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
    const uint32_t rows_per_head = get_common_arg_val<uint32_t>(rows_arg + 1);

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

    // the compute kernel's row-max reduce scaler: one bf16 tile of 1.0
    cbs.reserve_back(1);
    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbs.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        s[i] = 0x3F803F80u;
    }
    asm volatile("fence" ::: "memory");
    cbs.push_back(1);

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    // rows 0-15 of the core's m-th unit, once the writer has reserved its selected tiles (its scores are then in front
    // of the score CBs: slot m % score_buffers; this RISC never moves those CBs' pointers, so they are the CBs' bases)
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
        moe_fused_select::select_rows<expert_tiles, sel_top_k>(
            scores, biased, 0, 16, valid, (u / row_tiles) * sel_experts, selected, ids);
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
        for (uint32_t c = 0; c < d_tiles; ++c) {
            noc.async_read(
                x_acc, cbx, x_page, {.page_id = (h * row_tiles + r) * d_tiles + c}, {.offset_bytes = c * x_page});
        }
        noc.async_read_barrier();
        cbx.push_back(d_tiles);
        if constexpr (fused) {
            if (u > start) {
                select_half(u - 1 - start);
            }
        }
    }
    if constexpr (fused) {
        if (count > 0) {
            select_half(count - 1);
        }
    }
}
