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
    constexpr uint32_t cb_sq_partial = get_compile_time_arg_val(10);
    constexpr uint32_t sem_gather_odd_id = get_compile_time_arg_val(11);
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t col_start = get_arg_val<uint32_t>(2);
    const uint32_t block_rows = get_arg_val<uint32_t>(3);
    const uint32_t block_cols = get_arg_val<uint32_t>(4);
    const uint32_t stagger = get_arg_val<uint32_t>(5);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(6);
    const uint32_t my_col_block = get_arg_val<uint32_t>(7);
    constexpr uint32_t peer_coords_base = 8;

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

    // multi_round_overlap: one combine round per tile-row k. This kernel (NCRISC, NoC0) owns the exchange so the
    // partial writes never queue behind the writer's DRAM-bound output stream on NoC1:
    //   read(0); for k { issue read(k+1); exchange(k); finish read(k+1); combine(k) }
    //   exchange(k): partial row k -> every row-group peer's gather slot k*n + my_col_block, write barrier, bump the
    //                peer's round-parity counter (even rounds SEM_GATHER, odd rounds SEM_GATHER_ODD).
    //   combine(k):  own parity counter >= (k/2+1)*n, then publish n gather tiles to compute.
    // Parity pair is required: a peer may send round k+1 before another peer's round k lands, but never round
    // k+2 before every peer's round-k data has landed everywhere (its rstd(k) needs all n round-k partials, and
    // each sender barriers its data writes before any of its increments).
    const uint32_t partial_tile_bytes = get_tile_size(cb_sq_partial);
    const uint32_t gather_base = get_write_ptr(cb_gather);  // same L1 address on every core of the program
    const uint32_t sem_addr_even = get_semaphore(sem_gather_id);
    const uint32_t sem_addr_odd = get_semaphore(sem_gather_odd_id);

    auto issue_row = [&](uint32_t r) {
        cb_reserve_back(cb_x, block_cols);
        const uint32_t l1_row = get_write_ptr(cb_x);
        const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
        uint32_t c = stagger;
        for (uint32_t i = 0; i < block_cols; ++i) {
            noc_async_read(x_acc.get_noc_addr(row_tile0 + c), l1_row + c * x_tile_bytes, x_tile_bytes);
            c = (c + 1 == block_cols) ? 0 : c + 1;
        }
    };

    {
        MaybeDeviceZoneScope("RD-x");
        issue_row(0);
        noc_async_read_barrier();
        cb_push_back(cb_x, block_cols);
    }
    // RMS_MR_GATE (host knob): issue row k+1's reads only after exchange(k) went out, so round k's partials are not
    // queued behind this core's own next-row read stream (and every core's row k lands before row k+1 competes).
    for (uint32_t k = 0; k < block_rows; ++k) {
#ifndef RMS_MR_GATE
        if (k + 1 < block_rows) {
            MaybeDeviceZoneScope("RD-x");
            issue_row(k + 1);
        }
#endif
        {
            {
                MaybeDeviceZoneScope("RD-partial-wait");
                cb_wait_front(cb_sq_partial, 1);
            }
            MaybeDeviceZoneScope("RD-exchange");
            const uint32_t src = get_read_ptr(cb_sq_partial);
            const uint32_t slot_addr = gather_base + (k * num_col_blocks + my_col_block) * partial_tile_bytes;
            for (uint32_t p = 0; p < num_col_blocks; ++p) {
                const uint32_t px = get_arg_val<uint32_t>(peer_coords_base + 2 * p);
                const uint32_t py = get_arg_val<uint32_t>(peer_coords_base + 2 * p + 1);
                noc_async_write(src, get_noc_addr(px, py, slot_addr), partial_tile_bytes);
            }
            noc_async_write_barrier();
            const uint32_t sem_addr = (k & 1) ? sem_addr_odd : sem_addr_even;
            for (uint32_t p = 0; p < num_col_blocks; ++p) {
                const uint32_t px = get_arg_val<uint32_t>(peer_coords_base + 2 * p);
                const uint32_t py = get_arg_val<uint32_t>(peer_coords_base + 2 * p + 1);
                noc_semaphore_inc(get_noc_addr(px, py, sem_addr), 1);
            }
            cb_pop_front(cb_sq_partial, 1);
        }
        if (k + 1 < block_rows) {
            MaybeDeviceZoneScope("RD-x");
#ifdef RMS_MR_GATE
            issue_row(k + 1);
#endif
            noc_async_read_barrier();
            cb_push_back(cb_x, block_cols);
        }
        {
            MaybeDeviceZoneScope("RD-gather-wait");
            const uint32_t sem_addr = (k & 1) ? sem_addr_odd : sem_addr_even;
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr), (k / 2 + 1) * num_col_blocks);
            cb_reserve_back(cb_gather, num_col_blocks);
            cb_push_back(cb_gather, num_col_blocks);
        }
    }

    // load_gamma after x (the reads it would otherwise queue behind finish first).
    if constexpr (gamma_on_reader == 2) {
        MaybeDeviceZoneScope("RD-gamma");
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, get_tile_size(cb_gamma));
        load_gamma_row0(cb_gamma, gamma_acc, col_start, block_cols, gamma_face_bytes, gamma_face_row_bytes);
    }

    noc_async_atomic_barrier();
}
