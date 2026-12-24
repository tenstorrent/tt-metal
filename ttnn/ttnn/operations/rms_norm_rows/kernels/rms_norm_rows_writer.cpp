// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm_rows writer (BRISC, NoC1).
//   load_gamma:        (GAMMA_FETCH_RISC == writer) gamma row 0 at kernel start, overlapping the reader's x reads
//   exchange_partials: send this core's block_rows partial tiles to every row-group peer (self included) at
//                      gather slot r*num_col_blocks + my_col_block, barrier, then bump each peer's counter
//   store:             stream the normalized block to DRAM, one tile-row (block_cols writes) per flush
// Raw NoC unicast + semaphore: ttnn.Mcast is a one-sender pipe; this is an all-gather in which every member
// sends a distinct slot (op_design.md, API Mapping, "Helpers considered and rejected").

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "rms_norm_rows_gamma_fetch.hpp"
#include "rms_norm_rows_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_sq_partial = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gather = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_col_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(6);
    constexpr uint32_t gamma_face_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t gamma_face_row_bytes = get_compile_time_arg_val(8);
    constexpr bool gamma_on_writer = get_compile_time_arg_val(9) != 0;  // GAMMA_FETCH_RISC knob
    constexpr auto out_args = TensorAccessorArgs<10>();
    constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t col_start = get_arg_val<uint32_t>(2);
    const uint32_t block_rows = get_arg_val<uint32_t>(3);
    const uint32_t block_cols = get_arg_val<uint32_t>(4);
    const uint32_t my_col_block = get_arg_val<uint32_t>(5);
    const uint32_t stagger = get_arg_val<uint32_t>(6);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(7);
    constexpr uint32_t peer_coords_base = 8;

    const uint32_t out_tile_bytes = get_tile_size(cb_out);
    const uint32_t partial_tile_bytes = get_tile_size(cb_sq_partial);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);

    // load_gamma (when this kernel is the gamma producer): issued at kernel start, overlapping the x reads.
    if constexpr (gamma_on_writer) {
        MaybeDeviceZoneScope("WR-gamma");
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, get_tile_size(cb_gamma));
        load_gamma_row0(cb_gamma, gamma_acc, col_start, block_cols, gamma_face_bytes, gamma_face_row_bytes);
    }

    // exchange_partials
    {
        {
            MaybeDeviceZoneScope("WR-partial-wait");
            cb_wait_front(cb_sq_partial, block_rows);
        }
        MaybeDeviceZoneScope("WR-exchange");
        const uint32_t src = get_read_ptr(cb_sq_partial);
        const uint32_t gather_base = get_write_ptr(cb_gather);  // same L1 address on every core of the program
        const uint32_t sem_addr = get_semaphore(sem_gather_id);
        for (uint32_t p = 0; p < num_col_blocks; ++p) {
            const uint32_t px = get_arg_val<uint32_t>(peer_coords_base + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(peer_coords_base + 2 * p + 1);
            for (uint32_t r = 0; r < block_rows; ++r) {
                const uint32_t slot = r * num_col_blocks + my_col_block;
                noc_async_write(
                    src + r * partial_tile_bytes,
                    get_noc_addr(px, py, gather_base + slot * partial_tile_bytes),
                    partial_tile_bytes);
            }
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < num_col_blocks; ++p) {
            const uint32_t px = get_arg_val<uint32_t>(peer_coords_base + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(peer_coords_base + 2 * p + 1);
            noc_semaphore_inc(get_noc_addr(px, py, sem_addr), 1);
        }
        cb_pop_front(cb_sq_partial, block_rows);
    }

    // store: one tile-row per flush, bank-staggered start column.
    for (uint32_t r = 0; r < block_rows; ++r) {
        {
            MaybeDeviceZoneScope("WR-out-wait");
            cb_wait_front(cb_out, block_cols);
        }
        MaybeDeviceZoneScope("WR-out");
        const uint32_t l1_row = get_read_ptr(cb_out);
        const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
        uint32_t c = stagger;
        for (uint32_t i = 0; i < block_cols; ++i) {
            noc_async_write(l1_row + c * out_tile_bytes, out_acc.get_noc_addr(row_tile0 + c), out_tile_bytes);
            c = (c + 1 == block_cols) ? 0 : c + 1;
        }
        noc_async_writes_flushed();
        cb_pop_front(cb_out, block_cols);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
