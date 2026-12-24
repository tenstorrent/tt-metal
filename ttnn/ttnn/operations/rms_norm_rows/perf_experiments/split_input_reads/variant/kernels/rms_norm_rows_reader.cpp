// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm_rows reader (NCRISC, NoC0).
//   store (split):  after the combine, store the tail block_cols - wr_tiles tiles of every output row on NoC0, in
//                   lockstep with the writer (it publishes a row via SEM_OUT_READY; this kernel reports SEM_OUT_DONE)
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
    constexpr uint32_t cb_out = get_compile_time_arg_val(10);
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(11);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(12);
    constexpr uint32_t out_depth_rows = get_compile_time_arg_val(13);  // cb_out capacity in rows
    constexpr auto x_args = TensorAccessorArgs<14>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr uint32_t sem_x_id = get_compile_time_arg_val(out_args.next_compile_time_args_offset());

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t col_start = get_arg_val<uint32_t>(2);
    const uint32_t block_rows = get_arg_val<uint32_t>(3);
    const uint32_t block_cols = get_arg_val<uint32_t>(4);
    const uint32_t stagger = get_arg_val<uint32_t>(5);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(6);
    const uint32_t out_addr = get_arg_val<uint32_t>(7);
    const uint32_t wr_tiles = get_arg_val<uint32_t>(8);  // tiles per row the writer (NoC1) stores; this kernel the rest
    const uint32_t xw_tiles =
        get_arg_val<uint32_t>(9);  // x tiles per row the writer (NoC1) reads; this kernel the rest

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
        volatile tt_l1_ptr uint32_t* sem_x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_id));
        for (uint32_t r = 0; r < block_rows; ++r) {
            cb_reserve_back(cb_x, block_cols);
            const uint32_t l1_row = get_write_ptr(cb_x);
            const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
            uint32_t c = (stagger + xw_tiles) % block_cols;  // split_input_reads: the writer reads the first xw_tiles
            for (uint32_t i = xw_tiles; i < block_cols; ++i) {
#ifndef ABL_READS  // TEMP-ABLATION
                noc_async_read(x_acc.get_noc_addr(row_tile0 + c), l1_row + c * x_tile_bytes, x_tile_bytes);
#endif
                c = (c + 1 == block_cols) ? 0 : c + 1;
            }
            noc_async_read_barrier();
            if (xw_tiles > 0) {
                MaybeDeviceZoneScope("RD-x-peer-wait");
                noc_semaphore_wait_min(sem_x, r + 1);
            }
            cb_push_back(cb_x, block_cols);
        }
    }

    // load_gamma after x (the reads it would otherwise queue behind finish first).
    if constexpr (gamma_on_reader == 2) {
        MaybeDeviceZoneScope("RD-gamma");
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, get_tile_size(cb_gamma));
        load_gamma_row0(cb_gamma, gamma_acc, col_start, block_cols, gamma_face_bytes, gamma_face_row_bytes);
    }

    // combine: all num_col_blocks partials (self included) have landed once the counter reaches num_col_blocks.
    {
        MaybeDeviceZoneScope("RD-gather-wait");
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather_id));
        noc_semaphore_wait_min(sem, num_col_blocks);
        cb_reserve_back(cb_gather, block_rows * num_col_blocks);
        cb_push_back(cb_gather, block_rows * num_col_blocks);
    }

    // store (split_output_writes): this kernel is idle after combine; it stores the tail block_cols - wr_tiles
    // tiles (staggered order) of every output row on NoC0, in lockstep with the writer via local semaphores.
    if (wr_tiles < block_cols) {
        MaybeDeviceZoneScope("RD-out");
        const uint32_t out_tile_bytes = get_tile_size(cb_out);
        const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);
        volatile tt_l1_ptr uint32_t* sem_ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
        volatile tt_l1_ptr uint32_t* sem_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
        // cb_out holds out_depth_rows rows and the writer pops one row at a time, so row r sits at ring slot
        // r % out_depth_rows; this kernel never moves cb_out's pointers, so its read pointer is the ring base.
        const uint32_t out_base = get_read_ptr(cb_out);
        const uint32_t c0 = (stagger + wr_tiles) % block_cols;
        for (uint32_t r = 0; r < block_rows; ++r) {
            noc_semaphore_wait_min(sem_ready, r + 1);
            const uint32_t l1_row = out_base + (r % out_depth_rows) * block_cols * out_tile_bytes;
            const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
            uint32_t c = c0;
            for (uint32_t i = wr_tiles; i < block_cols; ++i) {
#ifndef ABL_WRITES  // TEMP-ABLATION
                noc_async_write(l1_row + c * out_tile_bytes, out_acc.get_noc_addr(row_tile0 + c), out_tile_bytes);
#endif
                c = (c + 1 == block_cols) ? 0 : c + 1;
            }
            noc_async_writes_flushed();
            noc_semaphore_set(sem_done, r + 1);
        }
        noc_async_write_barrier();
    }
}
