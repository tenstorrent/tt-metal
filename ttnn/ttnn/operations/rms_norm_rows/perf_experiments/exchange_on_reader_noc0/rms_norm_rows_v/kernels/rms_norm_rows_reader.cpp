// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm_rows reader (NCRISC, NoC0).
//   load_block:   x rows of this core's block (block_cols reads per barrier, bank-staggered start column)
//   load_gamma:   (GAMMA_FETCH_RISC == reader_first / reader_after) gamma row 0, ahead of / after the x reads
//   combine:      wait until all row-group peers' partials landed in cb_gather (semaphore == num_col_blocks),
//                 then publish them to compute
// The gather slots are written remotely by the peers' writers at the CB base address; this kernel only
// moves the CB credit once the data is there (single use, one combine round per core).

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "rms_norm_rows_gamma_fetch.hpp"
#include "rms_norm_rows_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gather = get_compile_time_arg_val(1);
    constexpr uint32_t cb_aux_zero = get_compile_time_arg_val(2);
    constexpr uint32_t num_col_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t tensor_col_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t sem_gather_id = get_compile_time_arg_val(5);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(6);
    constexpr uint32_t gamma_face_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t gamma_face_row_bytes = get_compile_time_arg_val(8);
    constexpr uint32_t gamma_on_reader =
        get_compile_time_arg_val(9);  // GAMMA_FETCH_RISC knob: 0 writer, 1 reader ahead of x, 2 reader after x
    constexpr auto x_args = TensorAccessorArgs<10>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t col_start = get_arg_val<uint32_t>(2);
    const uint32_t block_rows = get_arg_val<uint32_t>(3);
    const uint32_t block_cols = get_arg_val<uint32_t>(4);
    const uint32_t stagger = get_arg_val<uint32_t>(5);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(6);

    const uint32_t x_tile_bytes = get_tile_size(cb_x);
    const auto x_acc = TensorAccessor(x_args, x_addr, x_tile_bytes);

    // TileSum auxiliary zero tile (consumed by combine_rstd's reduce).
    {
        DataflowBuffer aux(cb_aux_zero);
        dataflow_kernel_lib::prepare_reduce_auxiliary_tiles<
            cb_aux_zero,
            compute_kernel_lib::ReduceAlgorithm::TileSum,
            ckernel::PoolType::SUM,
            ckernel::ReduceDim::REDUCE_ROW>(aux);
    }

    // load_gamma (when this kernel is the gamma producer): queued ahead of the x reads.
    if constexpr (gamma_on_reader == 1) {
        MaybeDeviceZoneScope("RD-gamma");
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, get_tile_size(cb_gamma));
        load_gamma_row0(cb_gamma, gamma_acc, col_start, block_cols, gamma_face_bytes, gamma_face_row_bytes);
    }

    // load_block: x, one tile-row (block_cols tiles) per barrier.
    {
        MaybeDeviceZoneScope("RD-x");
        for (uint32_t r = 0; r < block_rows; ++r) {
            cb_reserve_back(cb_x, block_cols);
            const uint32_t l1_row = get_write_ptr(cb_x);
            const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
            uint32_t c = stagger;
            for (uint32_t i = 0; i < block_cols; ++i) {
#ifndef ABL_READS  // TEMP-ABLATION
                noc_async_read(x_acc.get_noc_addr(row_tile0 + c), l1_row + c * x_tile_bytes, x_tile_bytes);
#endif
                c = (c + 1 == block_cols) ? 0 : c + 1;
            }
            noc_async_read_barrier();
            cb_push_back(cb_x, block_cols);
        }
    }

    // load_gamma after x (the reads it would otherwise queue behind finish first).
    if constexpr (gamma_on_reader == 2) {
        MaybeDeviceZoneScope("RD-gamma");
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, get_tile_size(cb_gamma));
        load_gamma_row0(cb_gamma, gamma_acc, col_start, block_cols, gamma_face_bytes, gamma_face_row_bytes);
    }

#ifdef EXCH_ON_READER
    // exchange_partials on NoC0 (variant): the reader is idle after its x reads and NoC0 carries no output writes.
    // Send this core's partials to every row-group peer (self included) at slot r*n + my_col_block, barrier,
    // then bump each peer's counter. EXCH_STAGGER starts at my own peer index to spread incoming traffic.
    {
        constexpr uint32_t cb_sq_partial = EXCH_CB_SQ_PARTIAL;
        const uint32_t my_col_block = get_arg_val<uint32_t>(7);
        constexpr uint32_t peer_coords_base = 8;
        {
            MaybeDeviceZoneScope("RD-partial-wait");
            cb_wait_front(cb_sq_partial, block_rows);
        }
        MaybeDeviceZoneScope("RD-exchange");
        const uint32_t partial_tile_bytes = get_tile_size(cb_sq_partial);
        const uint32_t src = get_read_ptr(cb_sq_partial);
        const uint32_t gather_base = get_write_ptr(cb_gather);  // same L1 address on every core of the program
        const uint32_t sem_addr = get_semaphore(sem_gather_id);
#ifdef EXCH_STAGGER
        const uint32_t p0 = my_col_block;
#else
        const uint32_t p0 = 0;
#endif
        uint32_t p = p0;
        for (uint32_t k = 0; k < num_col_blocks; ++k) {
            const uint32_t px = get_arg_val<uint32_t>(peer_coords_base + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(peer_coords_base + 2 * p + 1);
            for (uint32_t r = 0; r < block_rows; ++r) {
                const uint32_t slot = r * num_col_blocks + my_col_block;
#ifndef ABL_EXCH  // TEMP-ABLATION
                noc_async_write(
                    src + r * partial_tile_bytes,
                    get_noc_addr(px, py, gather_base + slot * partial_tile_bytes),
                    partial_tile_bytes);
#endif
            }
            p = (p + 1 == num_col_blocks) ? 0 : p + 1;
        }
        noc_async_write_barrier();
        p = p0;
        for (uint32_t k = 0; k < num_col_blocks; ++k) {
            const uint32_t px = get_arg_val<uint32_t>(peer_coords_base + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(peer_coords_base + 2 * p + 1);
            noc_semaphore_inc(get_noc_addr(px, py, sem_addr), 1);
            p = (p + 1 == num_col_blocks) ? 0 : p + 1;
        }
        cb_pop_front(cb_sq_partial, block_rows);
    }
#endif

    // combine: all num_col_blocks partials (self included) have landed once the counter reaches num_col_blocks.
    {
        MaybeDeviceZoneScope("RD-gather-wait");
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather_id));
        noc_semaphore_wait_min(sem, num_col_blocks);
        cb_reserve_back(cb_gather, block_rows * num_col_blocks);
        cb_push_back(cb_gather, block_rows * num_col_blocks);
    }
#ifdef EXCH_ON_READER
    noc_async_atomic_barrier();
#endif
}
