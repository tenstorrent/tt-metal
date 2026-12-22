// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"
#include "../persistent.h"

// The persistent op's sharded router, a partial core (RISCV_0). The op's chips split the router by expert: chip
// m scores experts [32m, 32m + 32), one tile column of the gate, whose [K, 32] slice for each layer is its own
// tensor (the layer table's router gate address), K-split over the partial cores; this core's k_slice tiles,
// rows [k_start, +k_slice), sit in its L1 (or wherever the layer's tensor puts them). Per iteration it
//   1. publishes the row (cb_rin is aliased over this core's replica shard) and reads its gate tiles of the
//      layer into cb_rw;
//   2. takes router_partial.cpp's 1x32 partial from cb_part and writes it into slot `part` of the reducer's
//      cb_parts (the same address there), then bumps the reducer's parts count (a GlobalSemaphore).
//
// Compile-time args:
//   0: cb_rin   1: k_tiles   2: cb_rw   3: k_slice   4: gate tile bytes   5: cb_part   6: cb_parts
//   7: part tile bytes   8+: TensorAccessorArgs(gate)
//
// Runtime args: 0: k_start   1: part (this core's slot)   2: reducer NoC x   3: reducer NoC y
//   4: the reducer's parts count address
//
// FE_NATIVE_ONE_ROW: a one-row request's row and partial take the CBs' one-row aliases (persistent.h), its partial
// FE_ONE_ROW_SCALAR_TILE_BYTES.

void kernel_main() {
    constexpr uint32_t cb_rin_id = get_compile_time_arg_val(0);
    constexpr uint32_t k_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rw_id = get_compile_time_arg_val(2);
    constexpr uint32_t k_slice = get_compile_time_arg_val(3);
    constexpr uint32_t gate_tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t cb_part_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_parts_id = get_compile_time_arg_val(6);
    constexpr uint32_t part_tile_bytes = get_compile_time_arg_val(7);
    constexpr auto gate_args = TensorAccessorArgs<8>();
#if defined(FE_RP_PREFETCH)
    // FE_RP_PREFETCH (banked): once the bank cores' streams are out (FE_RP_NOTIFY banks each bump FE_RP_NOTIFY_SEM
    // here), the next layer's (layer + 1) gate slice is read into cb_rw ahead of its go; the next header's gate
    // address is checked against it (another layer: read as usual).
    constexpr auto lt_args = TensorAccessorArgs<gate_args.next_compile_time_args_offset()>();
    constexpr uint32_t num_layers = get_compile_time_arg_val(lt_args.next_compile_time_args_offset());
    constexpr uint32_t kPfTrid = 5;
    const auto layer_table = TensorAccessor(lt_args, get_arg_val<uint32_t>(5u + FE_RP_NOTIFY));
    uint32_t pf_gate = 0;
#endif
#if defined(FE_RP_COLS)
    // FE_RP_COLS (the column router): the chip's gate holds FE_RP_COLS tile columns; this core's is column `gate_col`.
    const uint32_t gate_col = get_arg_val<uint32_t>(6u + FE_RP_NOTIFY);
    auto gate_page = [&](uint32_t k) { return k * FE_RP_COLS + gate_col; };
#else
    auto gate_page = [&](uint32_t k) { return k; };
#endif

    const uint32_t k_start = get_arg_val<uint32_t>(0);
    const uint32_t part = get_arg_val<uint32_t>(1);
    const uint32_t reducer_x = get_arg_val<uint32_t>(2);
    const uint32_t reducer_y = get_arg_val<uint32_t>(3);
    const uint32_t parts_count_addr = get_arg_val<uint32_t>(4);
#if defined(FE_RP_ROUTE_MAILBOX)
    // TT_FE_PARTS_ROUTE: the control core writes this core's K slice of each row into cb_rin itself (every partial
    // core's at the same address): part 0 tells it where, once a launch.
    if (part == 0u) {
        noc_inline_dw_write(
            get_noc_addr(FE_CTRL_X, FE_CTRL_Y, get_semaphore(FE_RP_ROUTE_MAILBOX)), get_write_ptr(cb_rin_id));
        noc_async_write_barrier();
    }
#endif

#if defined(FE_RP_IDLE)
    // FE_RP_IDLE: this chip's candidates are never merged (its experts are all padding), so its gate slice is never
    // read; the slice's space is zeroed once, so the scores it computes stay finite.
    {
        auto* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rw_id));
        for (uint32_t i = 0; i < k_slice * gate_tile_bytes / 4u; ++i) {
            w[i] = 0u;
        }
    }
#endif
    uint32_t iter = 0;
    for (; fe_begin_iteration(iter, cb_rin_id, k_tiles, /*has_writer=*/false); ++iter) {
        const bool one_row = fe_one_row();
        const uint32_t cb_rin = fe_cb(cb_rin_id, one_row);
        const uint32_t cb_part = fe_cb(cb_part_id, one_row);
        const uint32_t cb_parts = fe_cb(cb_parts_id, one_row);
        const uint32_t part_bytes = one_row ? FE_ONE_ROW_SCALAR_TILE_BYTES : part_tile_bytes;
        cb_reserve_back(cb_rin, k_tiles);
        cb_push_back(cb_rin, k_tiles);
        bool pf_hit = false;
#if defined(FE_RP_PREFETCH)
        if (pf_gate != 0u) {
            noc_async_read_barrier_with_trid(kPfTrid);
            noc_async_read_set_trid(0);
            pf_hit = pf_gate == fe_header(kFeHdrRouterGate);
            pf_gate = 0;
        }
        if (pf_hit) {
            cb_reserve_back(cb_rw_id, k_slice);
            cb_push_back(cb_rw_id, k_slice);
        }
#endif
#if defined(FE_RP_IDLE)
        pf_hit = true;
        cb_reserve_back(cb_rw_id, k_slice);
        cb_push_back(cb_rw_id, k_slice);
#endif
        if (!pf_hit) {
            DeviceZoneScopedN("FE_R_PART_READ");
            const auto gate = TensorAccessor(gate_args, fe_header(kFeHdrRouterGate));
            cb_reserve_back(cb_rw_id, k_slice);
            const uint32_t dst = get_write_ptr(cb_rw_id);
            for (uint32_t t = 0; t < k_slice; ++t) {
                noc_async_read(gate.get_noc_addr(gate_page(k_start + t)), dst + t * gate_tile_bytes, gate_tile_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_rw_id, k_slice);
        }
#if defined(FE_RP_NOTIFY)
        // Banked path: the bank streams hold off until every part's gate slice is in (runtime args 5+: the bank
        // cores' NoC x << 16 | y), so these reads do not queue behind them.
        for (uint32_t b = 0; b < FE_RP_NOTIFY; ++b) {
            const uint32_t xy = get_arg_val<uint32_t>(5u + b);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFFu, get_semaphore(FE_RP_NOTIFY_SEM)), 1);
        }
#endif
        cb_wait_front(cb_part, 1);
        noc_async_write(
            get_read_ptr(cb_part),
            get_noc_addr(reducer_x, reducer_y, get_write_ptr(cb_parts) + part * part_bytes),
            part_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(reducer_x, reducer_y, parts_count_addr), 1);
        noc_async_atomic_barrier();
        cb_pop_front(cb_part, 1);
#if defined(FE_RP_PREFETCH) && !defined(FE_RP_IDLE)
        {
            DeviceZoneScopedN("FE_R_PART_PREFETCH");
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(FE_RP_NOTIFY_SEM)),
                FE_RP_NOTIFY * (iter + 1u));
            const uint32_t layer = fe_header(kFeHdrLayer);
            const uint32_t next = layer + 1u >= num_layers ? 0u : layer + 1u;
            // Scratch for the header: the gate slice's own space (free once the compute popped it, below).
            cb_reserve_back(cb_rw_id, k_slice);
            const uint32_t dst = get_write_ptr(cb_rw_id);
            noc_async_read(layer_table.get_noc_addr(next), dst, kFeHdrWords * 4u);
            noc_async_read_barrier();
            invalidate_l1_cache();
            const uint32_t gate_addr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst)[kFeHdrRouterGate];
            const auto gate = TensorAccessor(gate_args, gate_addr);
            noc_async_read_set_trid(kPfTrid);
            for (uint32_t t = 0; t < k_slice; ++t) {
                noc_async_read(gate.get_noc_addr(gate_page(k_start + t)), dst + t * gate_tile_bytes, gate_tile_bytes);
            }
            noc_async_read_set_trid(0);
            pf_gate = gate_addr;
        }
#endif
    }
#if defined(FE_RP_PREFETCH)
    if (pf_gate != 0u) {
        noc_async_read_barrier_with_trid(kPfTrid);
    }
#endif
}
