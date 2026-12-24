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

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t col_start = get_arg_val<uint32_t>(2);
    const uint32_t block_rows = get_arg_val<uint32_t>(3);
    const uint32_t block_cols = get_arg_val<uint32_t>(4);
    const uint32_t stagger = get_arg_val<uint32_t>(5);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(6);
    const uint32_t out_addr = get_arg_val<uint32_t>(7);
    const uint32_t wr_tiles = get_arg_val<uint32_t>(8);  // tiles per row the writer (NoC1) stores; this kernel the rest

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

    // load_block (tail_compression): x rows, each issued in full up front but split into sub-row chunks of xchunk
    // tiles, each chunk tagged with its own NoC transaction id; chunk q is pushed as soon as its trid drains, so
    // compute's square pass (Cumulative wait) runs under the remaining reads instead of after the whole row.
    // xchunk == block_cols reproduces the one-barrier-per-row baseline. Raw trid barriers: no kernel_lib helper
    // exposes per-transaction-id read completion.
    const uint32_t xchunk = get_arg_val<uint32_t>(10);
    {
        MaybeDeviceZoneScope("RD-x");
        for (uint32_t r = 0; r < block_rows; ++r) {
            cb_reserve_back(cb_x, block_cols);
            const uint32_t l1_row = get_write_ptr(cb_x);
            const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
            uint32_t trid = 1;
            for (uint32_t cs = 0; cs < block_cols; cs += xchunk, ++trid) {
                const uint32_t len = (block_cols - cs < xchunk) ? block_cols - cs : xchunk;
                const uint32_t st = stagger % len;
                noc_async_read_set_trid(trid);
                for (uint32_t i = 0; i < len; ++i) {
                    const uint32_t c = cs + ((st + i) % len);
#ifndef ABL_READS  // TEMP-ABLATION
                    noc_async_read(x_acc.get_noc_addr(row_tile0 + c), l1_row + c * x_tile_bytes, x_tile_bytes);
#endif
                }
            }
            noc_async_read_set_trid(0);
            trid = 1;
            for (uint32_t cs = 0; cs < block_cols; cs += xchunk, ++trid) {
                const uint32_t len = (block_cols - cs < xchunk) ? block_cols - cs : xchunk;
                noc_async_read_barrier_with_trid(trid);
                cb_push_back(cb_x, len);
            }
        }
        noc_async_read_barrier();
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

    // store (split_output_writes, tail_compression chunks): this kernel is idle after combine; it stores the tail
    // len - wr_c tiles (chunk-local staggered order) of every output chunk on NoC0, in lockstep with the writer via
    // local semaphores (ready = chunks published, done = chunks this kernel has flushed). Tile t = r*block_cols + col
    // sits at ring slot t % cap; this kernel never moves cb_out's pointers, so its read pointer is the ring base.
    const uint32_t chunk = get_arg_val<uint32_t>(9);
    if (wr_tiles < block_cols) {
        MaybeDeviceZoneScope("RD-out");
        const uint32_t out_tile_bytes = get_tile_size(cb_out);
        const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);
        volatile tt_l1_ptr uint32_t* sem_ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
        volatile tt_l1_ptr uint32_t* sem_done =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
        const uint32_t ring = get_read_ptr(cb_out);
        const uint32_t cap = out_depth_rows * block_cols;
        uint32_t k = 0;
        for (uint32_t r = 0; r < block_rows; ++r) {
            const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
            for (uint32_t cs = 0; cs < block_cols; cs += chunk) {
                const uint32_t len = (block_cols - cs < chunk) ? block_cols - cs : chunk;
                const uint32_t wr_c = (wr_tiles * len + block_cols / 2) / block_cols;
                const uint32_t st = stagger % len;
                noc_semaphore_wait_min(sem_ready, k + 1);
                for (uint32_t i = wr_c; i < len; ++i) {
                    const uint32_t col = cs + ((st + i) % len);
                    const uint32_t slot = (r * block_cols + col) % cap;
#ifndef ABL_WRITES  // TEMP-ABLATION
                    noc_async_write(
                        ring + slot * out_tile_bytes, out_acc.get_noc_addr(row_tile0 + col), out_tile_bytes);
#endif
                }
                noc_async_writes_flushed();
                ++k;
                noc_semaphore_set(sem_done, k);
            }
        }
        noc_async_write_barrier();
    }
}
