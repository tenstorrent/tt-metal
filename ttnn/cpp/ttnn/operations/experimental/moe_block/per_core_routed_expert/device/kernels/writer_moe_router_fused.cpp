// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// moe_router with the top-k fused, writer. Per unit (head, row tile; reader_moe_router_scores.cpp's deal with the whole
// head as the group): from the compute kernel's scores and biased scores of all the head's experts (cb_scores /
// cb_biased, fp32 tiles in L1) each row's top_k experts by biased score (ties: the lower expert; the same rule and
// result as ttnn.topk + moe_router_topk's fix-up), their unbiased scores to cb_selected (choice j of row i: tile j,
// row i, column 0) for the compute kernel's weights, the ids kept here; then, one unit behind, the unit's packed
// routing (moe_router_topk's packed layout: ids, weights' upper and lower fp32 halves; rows past T: id 0xFFFF,
// weight 0) as whole UINT16 tiles.
//
// The selection is split over both data-movement RISCs: the reader selects rows 0-15 of each unit, this RISC rows
// 16-31, into the same selected tiles and ids. sem_reserved (set here: unit n's scores are in front and its selected
// tiles reserved) lets the reader start unit n; sem_selected (set by the reader) says it has finished it.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "moe_router_fused_select.hpp"

namespace {

constexpr uint32_t cb_scores = get_named_compile_time_arg_val("cb_scores");
constexpr uint32_t cb_biased = get_named_compile_time_arg_val("cb_biased");
constexpr uint32_t cb_selected = get_named_compile_time_arg_val("cb_selected");
constexpr uint32_t cb_weights = get_named_compile_time_arg_val("cb_weights");
constexpr uint32_t cb_staging = get_named_compile_time_arg_val("cb_staging");
constexpr uint32_t ET = get_named_compile_time_arg_val("expert_tiles");
// the row-derived words (common args rows_arg ..: tile rows per head, rows per head, units), set first in kernel_main
constexpr uint32_t rows_arg = get_named_compile_time_arg_val("rows_arg");
uint32_t RT, rows_per_head, num_units;
constexpr uint32_t num_cores = get_named_compile_time_arg_val("num_cores");
constexpr uint32_t grid_y = get_named_compile_time_arg_val("grid_y");
constexpr uint32_t top_k = get_named_compile_time_arg_val("top_k");
constexpr uint32_t num_experts = get_named_compile_time_arg_val("num_experts");
constexpr uint32_t routing_tiles = get_named_compile_time_arg_val("routing_tiles");
constexpr uint32_t sem_reserved = get_named_compile_time_arg_val("sem_reserved");
constexpr uint32_t sem_selected = get_named_compile_time_arg_val("sem_selected");
constexpr uint32_t ids_offset = get_named_compile_time_arg_val("ids_offset");  // in cb_staging: after the routing

constexpr uint32_t TILE_WORDS = 1024;          // fp32 tile
constexpr uint32_t ROUTING_TILE_BYTES = 2048;  // UINT16 tile
constexpr uint32_t IDS_ROW_WORDS = moe_fused_select::IDS_ROW_WORDS;
constexpr uint32_t IDS_BYTES = 32 * IDS_ROW_WORDS * 4;

using moe_fused_select::at32;

}  // namespace

void kernel_main() {
    RT = get_common_arg_val<uint32_t>(rows_arg);
    rows_per_head = get_common_arg_val<uint32_t>(rows_arg + 1);
    num_units = get_common_arg_val<uint32_t>(rows_arg + 2);
    constexpr auto routing_args = TensorAccessorArgs<0>();
    const auto routing_acc = TensorAccessor(routing_args, get_common_arg_val<uint32_t>(0), ROUTING_TILE_BYTES);

    Noc noc;
    CircularBuffer cbo(cb_scores), cbo2(cb_biased), cbsel(cb_selected), cbw(cb_weights), cbst(cb_staging);
    // staging: one unit's routing tiles, then two units' ids
    const uint32_t staging_l1 = cbst.get_write_ptr();
    const uint32_t ids_l1 = staging_l1 + ids_offset;
    for (uint32_t i = 0; i < ids_offset / 2; ++i) {
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging_l1)[i] = 0;  // the unused columns
    }

    const uint32_t me = get_absolute_logical_x() * grid_y + get_absolute_logical_y();
    const uint32_t BASE = num_units / num_cores, REM = num_units % num_cores;
    const uint32_t count = BASE + (me < REM ? 1 : 0);
    const uint32_t start = me * BASE + (me < REM ? me : REM);

    const auto valid_rows = [](uint32_t u) {
        const uint32_t t0 = (u % RT) * 32;
        return rows_per_head <= t0 ? 0u : (rows_per_head - t0 < 32 ? rows_per_head - t0 : 32u);
    };

    // column c of row i: tile c / 32, face (i / 16, (c / 16) % 2), half-word (i % 16) * 16 + c % 16
    const auto at16 = [](uint32_t i, uint32_t c) {
        return (c >> 5) * 1024 + ((i >> 4) * 2 + ((c >> 4) & 1)) * 256 + (i & 15) * 16 + (c & 15);
    };

    // unit u's routing tiles from its ids (buffer b) and the compute kernel's weights
    const auto write_unit = [&](uint32_t u, uint32_t b) {
        volatile tt_l1_ptr uint16_t* rows16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(staging_l1);
        const uint32_t valid = valid_rows(u);
        const volatile tt_l1_ptr uint32_t* ids =
            reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(ids_l1 + b * IDS_BYTES);
        cbw.wait_front(top_k);
        asm volatile("fence" ::: "memory");  // Blackhole: drop stale L1 cache lines of the pages
        const volatile tt_l1_ptr uint32_t* w = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(cbw.get_read_ptr());
        for (uint32_t i = 0; i < 32; ++i) {
            for (uint32_t j = 0; j < top_k; ++j) {
                const uint32_t wb = i < valid ? w[j * TILE_WORDS + at32(i, 0)] : 0;
                rows16[at16(i, j)] = i < valid ? ids[i * IDS_ROW_WORDS + j] : 0xFFFFu;
                rows16[at16(i, top_k + j)] = wb >> 16;
                rows16[at16(i, 2 * top_k + j)] = wb & 0xFFFFu;
            }
        }
        asm volatile("fence" ::: "memory");
        for (uint32_t c = 0; c < routing_tiles; ++c) {
            noc.async_write(
                CoreLocalMem<uint32_t>(staging_l1 + c * ROUTING_TILE_BYTES),
                routing_acc,
                ROUTING_TILE_BYTES,
                {},
                {.page_id = u * routing_tiles + c});
        }
        noc.async_write_barrier();
        cbw.pop_front(top_k);
    };

    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t u = start + n;
        cbo.wait_front(ET);
        cbo2.wait_front(ET);
        cbsel.reserve_back(top_k);
        asm volatile("fence" ::: "memory");
        // plain loads after the fence (the pages are not written while this unit holds them)
        const uint32_t* scores = reinterpret_cast<const uint32_t*>(cbo.get_read_ptr());
        const uint32_t* biased = reinterpret_cast<const uint32_t*>(cbo2.get_read_ptr());
        volatile tt_l1_ptr uint32_t* selected = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsel.get_write_ptr());
        volatile tt_l1_ptr uint32_t* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ids_l1 + (n % 2) * IDS_BYTES);
        // the reader selects rows 0-15: it may start now
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_reserved)), n + 1);
        asm volatile("fence" ::: "memory");
        moe_fused_select::select_rows<ET, top_k>(
            scores, biased, 16, 32, valid_rows(u), (u / RT) * num_experts, selected, ids);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_selected)), n + 1);
        asm volatile("fence" ::: "memory");  // the stores reach L1 before the pages are handed on
        cbsel.push_back(top_k);
        cbo.pop_front(ET);
        cbo2.pop_front(ET);
        if (n > 0) {
            write_unit(u - 1, (n - 1) % 2);
        }
    }
    if (count > 0) {
        write_unit(start + count - 1, (count - 1) % 2);
    }
}
