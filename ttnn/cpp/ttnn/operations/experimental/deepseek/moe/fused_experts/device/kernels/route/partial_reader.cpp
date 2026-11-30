// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

// route_decode, a partial core (RISCV_0): column `col` of the gate (its experts [32 col, +32)), K-part `part`. Reads
// the row's tiles [k_start, +k_slice) -- 1x32 tiles, 64 bytes each, contiguous in the ROW_MAJOR row -- into cb_x and
// the gate's tiles (k_start + t, col) into cb_w, takes the compute's 1x32 partial of the column's logits from cb_part
// and writes it into slot `part` of the column's reducer's cb_parts (at the same address there), then bumps the
// reducer's sem_parts.
//
// The row's slice is the same for every column of a K-part, whose cores are one row of the grid: the row's first core
// reads it and multicasts it to the rest (sem_x), so the row's bank serves 8 reads, not 96.
//
// Compile-time args: 0: cb_x   1: cb_w   2: cb_part   3: cb_parts   4: k_slice   5: num_cols (gate tile columns)
//   6: sem_parts   7: gate_in_l1 (cb_w sits over this core's shard of the L1 gate: nothing to read)
//   8: sem_x   9: sem_fill_go (kNoFill: none; else set once this core's matmul has consumed its gate shard, for the
//   request's gate-cache fill on this core)   10+: TensorAccessorArgs(input), then TensorAccessorArgs(gate)
// Runtime args: 0: input address   1: gate address   2: col   3: part   4: reducer NoC x   5: reducer NoC y
//   6-9: the K-part row's multicast rectangle (NoC start x, y, end x, y; the row's first core only)

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_part = get_compile_time_arg_val(2);
    constexpr uint32_t cb_parts = get_compile_time_arg_val(3);
    constexpr uint32_t k_slice = get_compile_time_arg_val(4);
    constexpr uint32_t num_cols = get_compile_time_arg_val(5);
    constexpr uint32_t sem_parts = get_compile_time_arg_val(6);
    constexpr bool gate_in_l1 = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t sem_x = get_compile_time_arg_val(8);
    constexpr uint32_t sem_fill_go = get_compile_time_arg_val(9);
    constexpr uint32_t kNoFill = 0xFFFFFFFFu;
    constexpr auto input_args = TensorAccessorArgs<10>();
    constexpr auto gate_args = TensorAccessorArgs<input_args.next_compile_time_args_offset()>();
    constexpr uint32_t kRowTileBytes = 64;  // a 1x32 bf16 tile

    const auto input = TensorAccessor(input_args, get_arg_val<uint32_t>(0));
    const auto gate = TensorAccessor(gate_args, get_arg_val<uint32_t>(1));
    const uint32_t col = get_arg_val<uint32_t>(2);
    const uint32_t part = get_arg_val<uint32_t>(3);
    const uint32_t reducer_x = get_arg_val<uint32_t>(4);
    const uint32_t reducer_y = get_arg_val<uint32_t>(5);
    const uint32_t k_start = part * k_slice;

    {
        DeviceZoneScopedN("ROUTE_PART_READ");
        cb_reserve_back(cb_x, k_slice);
        cb_reserve_back(cb_w, k_slice);
        const uint32_t x_l1 = get_write_ptr(cb_x);
        auto* x_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x));
        if (col == 0u) {
            noc_async_read(input.get_noc_addr(0) + k_start * kRowTileBytes, x_l1, k_slice * kRowTileBytes);
            noc_async_read_barrier();
            if constexpr (num_cols > 1u) {
                const uint64_t mcast = get_noc_multicast_addr(
                    get_arg_val<uint32_t>(6),
                    get_arg_val<uint32_t>(7),
                    get_arg_val<uint32_t>(8),
                    get_arg_val<uint32_t>(9),
                    x_l1);
                noc_async_write_multicast(x_l1, mcast, k_slice * kRowTileBytes, num_cols - 1u);
                *x_ready = 1;
                const uint64_t sem_mcast = get_noc_multicast_addr(
                    get_arg_val<uint32_t>(6),
                    get_arg_val<uint32_t>(7),
                    get_arg_val<uint32_t>(8),
                    get_arg_val<uint32_t>(9),
                    reinterpret_cast<uint32_t>(x_ready));
                noc_semaphore_set_multicast(reinterpret_cast<uint32_t>(x_ready), sem_mcast, num_cols - 1u);
            }
        } else {
            noc_semaphore_wait(x_ready, 1);
        }
        if constexpr (!gate_in_l1) {
            const uint32_t w_tile_bytes = get_tile_size(cb_w);
            const uint32_t w_l1 = get_write_ptr(cb_w);
            for (uint32_t t = 0; t < k_slice; ++t) {
                noc_async_read_tile((k_start + t) * num_cols + col, gate, w_l1 + t * w_tile_bytes);
            }
        } else {
            (void)gate;
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, k_slice);
        cb_push_back(cb_w, k_slice);
    }

    cb_wait_front(cb_part, 1);
    if constexpr (sem_fill_go != kNoFill) {
        // The matmul has read every tile of the shard: the next layer's gate may overwrite it.
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_fill_go)) = 1;
    }
    noc_async_write(
        get_read_ptr(cb_part),
        get_noc_addr(reducer_x, reducer_y, get_write_ptr(cb_parts) + part * kRowTileBytes),
        kRowTileBytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(reducer_x, reducer_y, get_semaphore(sem_parts)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(cb_part, 1);
}
