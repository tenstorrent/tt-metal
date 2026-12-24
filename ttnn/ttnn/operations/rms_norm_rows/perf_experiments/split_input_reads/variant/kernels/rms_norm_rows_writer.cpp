// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm_rows writer (BRISC, NoC1).
//   load_gamma:        (GAMMA_FETCH_RISC == writer / writer_shared) gamma row 0 at kernel start, overlapping the x
//   reads;
//                      writer_shared fetches each tile once per hidden-block column and forwards it to the column peers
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
    // GAMMA_FETCH_RISC knob: 0 = reader fetches gamma, 1 = this kernel fetches all of its block's gamma rows,
    // 2 = shared: this kernel fetches 1/num_row_groups of them and forwards them to its hidden-block column peers.
    constexpr uint32_t gamma_writer_mode = get_compile_time_arg_val(9);
    constexpr uint32_t sem_gamma_id = get_compile_time_arg_val(10);
    // Split output stream: local semaphores shared with the reader (NCRISC/NoC0), which stores the tail
    // block_cols - wr_tiles tiles of every row. ready = rows published, done = rows the reader has flushed.
    constexpr uint32_t sem_ready_id = get_compile_time_arg_val(11);
    constexpr uint32_t sem_done_id = get_compile_time_arg_val(12);
    constexpr auto out_args = TensorAccessorArgs<13>();
    constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    // split_input_reads: this kernel reads the first xw_tiles (staggered order) of every x row on NoC1 straight into
    // cb_x's slots; the reader stays cb_x's only producer and pushes a row once SEM_X_READY says this share landed.
    constexpr auto x_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_x = get_compile_time_arg_val(x_args.next_compile_time_args_offset());
    constexpr uint32_t sem_x_id = get_compile_time_arg_val(x_args.next_compile_time_args_offset() + 1);

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t col_start = get_arg_val<uint32_t>(2);
    const uint32_t block_rows = get_arg_val<uint32_t>(3);
    const uint32_t block_cols = get_arg_val<uint32_t>(4);
    const uint32_t my_col_block = get_arg_val<uint32_t>(5);
    const uint32_t stagger = get_arg_val<uint32_t>(6);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(7);
    const uint32_t my_row_group = get_arg_val<uint32_t>(8);
    const uint32_t num_row_groups = get_arg_val<uint32_t>(9);
    constexpr uint32_t peer_coords_base = 10;  // num_col_blocks row-group peers, then num_row_groups column peers
    const uint32_t col_peer_coords_base = peer_coords_base + 2 * num_col_blocks;

    const uint32_t out_tile_bytes = get_tile_size(cb_out);
    const uint32_t partial_tile_bytes = get_tile_size(cb_sq_partial);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);

    // load_block (split_input_reads share), ahead of the gamma fetch: x rows are on the critical path, gamma
    // is not needed until normalize. cb_x is fully resident (block_rows x block_cols pages, single use), so row r
    // sits at its base + r * block_cols tiles -- the address the reader's cb_reserve_back returns for that row.
    const uint32_t xw_args_base = col_peer_coords_base + 2 * num_row_groups + 1;
    const uint32_t xw_tiles = get_arg_val<uint32_t>(xw_args_base + 1);
    // v2: the shared gamma fetch's DRAM reads are issued first (tiny, no barrier) so the x share's barrier also
    // covers them and the forward/exchange after it is not delayed by a second DRAM round trip.
    if constexpr (gamma_writer_mode == 2) {
        const uint32_t gamma_tile_bytes = get_tile_size(cb_gamma);
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, gamma_tile_bytes);
        cb_reserve_back(cb_gamma, block_cols);
        const uint32_t l1 = get_write_ptr(cb_gamma);
        for (uint32_t c = my_row_group; c < block_cols; c += num_row_groups) {
            const uint32_t dst = l1 + c * gamma_tile_bytes;
            noc_async_read(gamma_acc.get_noc_addr(col_start + c, 0), dst, gamma_face_row_bytes);
            noc_async_read(
                gamma_acc.get_noc_addr(col_start + c, gamma_face_bytes), dst + gamma_face_bytes, gamma_face_row_bytes);
        }
    }
    if (xw_tiles > 0) {
        MaybeDeviceZoneScope("WR-x");
        const uint32_t x_addr = get_arg_val<uint32_t>(xw_args_base);
        const uint32_t x_tile_bytes = get_tile_size(cb_x);
        const auto x_acc = TensorAccessor(x_args, x_addr, x_tile_bytes);
        const uint32_t x_base = get_write_ptr(cb_x);
        volatile tt_l1_ptr uint32_t* sem_x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_id));
        for (uint32_t r = 0; r < block_rows; ++r) {
            const uint32_t l1_row = x_base + r * block_cols * x_tile_bytes;
            const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
            uint32_t c = stagger;
            for (uint32_t i = 0; i < xw_tiles; ++i) {
#ifndef ABL_READS  // TEMP-ABLATION
                noc_async_read(x_acc.get_noc_addr(row_tile0 + c), l1_row + c * x_tile_bytes, x_tile_bytes);
#endif
                c = (c + 1 == block_cols) ? 0 : c + 1;
            }
            noc_async_read_barrier();
            noc_semaphore_set(sem_x, r + 1);
        }
    }

    // load_gamma (when this kernel is the gamma producer): issued at kernel start, overlapping the x reads.
    if constexpr (gamma_writer_mode == 1) {
        MaybeDeviceZoneScope("WR-gamma");
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, get_tile_size(cb_gamma));
        load_gamma_row0(cb_gamma, gamma_acc, col_start, block_cols, gamma_face_bytes, gamma_face_row_bytes);
    }

    // load_gamma, shared: every core of a hidden-block column needs the same gamma rows, so each fetches the tiles
    // c ≡ my_row_group (mod num_row_groups) from DRAM and writes them into the same cb_gamma slot of every column peer
    // (cb_gamma sits at the same L1 address on all cores). DRAM requests drop from num_row_groups x to 1 x per tile.
    if constexpr (gamma_writer_mode == 2) {
        MaybeDeviceZoneScope("WR-gamma-shared");
        const uint32_t gamma_tile_bytes = get_tile_size(cb_gamma);
        const uint32_t l1 = get_write_ptr(cb_gamma);  // reads issued above, ahead of the x share
        noc_async_read_barrier();
        const uint32_t sem_gamma_addr = get_semaphore(sem_gamma_id);
        for (uint32_t p = 0; p < num_row_groups; ++p) {
            if (p == my_row_group) {
                continue;
            }
            const uint32_t px = get_arg_val<uint32_t>(col_peer_coords_base + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(col_peer_coords_base + 2 * p + 1);
            for (uint32_t c = my_row_group; c < block_cols; c += num_row_groups) {
                const uint32_t src = l1 + c * gamma_tile_bytes;
                noc_async_write(src, get_noc_addr(px, py, src), gamma_face_row_bytes);
                noc_async_write(
                    src + gamma_face_bytes, get_noc_addr(px, py, src + gamma_face_bytes), gamma_face_row_bytes);
            }
        }
        noc_async_write_barrier();
        if (my_row_group < block_cols) {  // contributors are the column peers that own at least one tile
            for (uint32_t p = 0; p < num_row_groups; ++p) {
                if (p == my_row_group) {
                    continue;
                }
                const uint32_t px = get_arg_val<uint32_t>(col_peer_coords_base + 2 * p);
                const uint32_t py = get_arg_val<uint32_t>(col_peer_coords_base + 2 * p + 1);
                noc_semaphore_inc(get_noc_addr(px, py, sem_gamma_addr), 1);
            }
        }
        const uint32_t contributors = num_row_groups < block_cols ? num_row_groups : block_cols;
        const uint32_t remote_contributors = contributors - (my_row_group < block_cols ? 1 : 0);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gamma_addr), remote_contributors);
        cb_push_back(cb_gamma, block_cols);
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
#ifndef ABL_EXCH  // TEMP-ABLATION
                noc_async_write(
                    src + r * partial_tile_bytes,
                    get_noc_addr(px, py, gather_base + slot * partial_tile_bytes),
                    partial_tile_bytes);
#endif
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

    // store: one tile-row per flush, bank-staggered start column. split_output_writes: this kernel (NoC1) writes
    // the first wr_tiles tiles of the staggered order, the reader (NoC0) the rest; cb_out keeps one consumer
    // (this kernel), which pops only after the reader reports its half flushed.
    const uint32_t wr_tiles = get_arg_val<uint32_t>(col_peer_coords_base + 2 * num_row_groups);
    const bool split = wr_tiles < block_cols;
    volatile tt_l1_ptr uint32_t* sem_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ready_id));
    volatile tt_l1_ptr uint32_t* sem_done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_done_id));
    for (uint32_t r = 0; r < block_rows; ++r) {
        {
            MaybeDeviceZoneScope("WR-out-wait");
            cb_wait_front(cb_out, block_cols);
        }
        MaybeDeviceZoneScope("WR-out");
        const uint32_t l1_row = get_read_ptr(cb_out);
        if (split) {
            noc_semaphore_set(sem_ready, r + 1);
        }
        const uint32_t row_tile0 = (row_start + r) * tensor_col_tiles + col_start;
        uint32_t c = stagger;
        for (uint32_t i = 0; i < wr_tiles; ++i) {
#ifndef ABL_WRITES  // TEMP-ABLATION
            noc_async_write(l1_row + c * out_tile_bytes, out_acc.get_noc_addr(row_tile0 + c), out_tile_bytes);
#endif
            c = (c + 1 == block_cols) ? 0 : c + 1;
        }
        noc_async_writes_flushed();
        if (split) {
            MaybeDeviceZoneScope("WR-out-peer-wait");
            noc_semaphore_wait_min(sem_done, r + 1);
        }
        cb_pop_front(cb_out, block_cols);
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
