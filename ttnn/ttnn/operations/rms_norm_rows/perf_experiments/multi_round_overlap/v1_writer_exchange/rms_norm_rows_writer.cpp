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
    constexpr uint32_t sem_gather_odd_id = get_compile_time_arg_val(11);
    constexpr auto out_args = TensorAccessorArgs<12>();
    constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();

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
        const auto gamma_acc = TensorAccessor(gamma_args, gamma_addr, gamma_tile_bytes);
        cb_reserve_back(cb_gamma, block_cols);
        const uint32_t l1 = get_write_ptr(cb_gamma);
        for (uint32_t c = my_row_group; c < block_cols; c += num_row_groups) {
            const uint32_t dst = l1 + c * gamma_tile_bytes;
            noc_async_read(gamma_acc.get_noc_addr(col_start + c, 0), dst, gamma_face_row_bytes);
            noc_async_read(
                gamma_acc.get_noc_addr(col_start + c, gamma_face_bytes), dst + gamma_face_bytes, gamma_face_row_bytes);
        }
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

    // multi_round_overlap: one combine round per tile-row k of this core's block.
    //   exchange(k): send partial row k to every row-group peer at gather slot k*n + my_col_block, barrier, bump the
    //                peer's round-parity counter (even rounds SEM_GATHER, odd rounds SEM_GATHER_ODD).
    //   combine(k):  wait own parity counter >= (k/2+1)*n, then publish n gather tiles to compute.
    //   store(k):    write output row k.
    // Order: exchange(0); for k { combine(k); exchange(k+1); store(k) } -- compute produces partial k+1 before out k.
    // Parity pair is required: a peer may send round k+1 before another peer's round k lands, but cannot send
    // round k+2 before every peer's round k data has landed everywhere (its rstd(k) needs all n round-k partials,
    // and each sender barriers its data writes before any of its increments).
    const uint32_t gather_base = get_write_ptr(cb_gather);  // same L1 address on every core of the program
    const uint32_t sem_addr_even = get_semaphore(sem_gather_id);
    const uint32_t sem_addr_odd = get_semaphore(sem_gather_odd_id);

    auto exchange = [&](uint32_t k) {
        {
            MaybeDeviceZoneScope("WR-partial-wait");
            cb_wait_front(cb_sq_partial, 1);
        }
        MaybeDeviceZoneScope("WR-exchange");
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
    };

    exchange(0);
    for (uint32_t k = 0; k < block_rows; ++k) {
        {
            MaybeDeviceZoneScope("WR-gather-wait");
            const uint32_t sem_addr = (k & 1) ? sem_addr_odd : sem_addr_even;
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr), (k / 2 + 1) * num_col_blocks);
            cb_reserve_back(cb_gather, num_col_blocks);
            cb_push_back(cb_gather, num_col_blocks);
        }
        if (k + 1 < block_rows) {
            exchange(k + 1);
        }
        {
            MaybeDeviceZoneScope("WR-out-wait");
            cb_wait_front(cb_out, block_cols);
        }
        MaybeDeviceZoneScope("WR-out");
        const uint32_t l1_row = get_read_ptr(cb_out);
        const uint32_t row_tile0 = (row_start + k) * tensor_col_tiles + col_start;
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
