// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t output_addr = get_arg_val<uint32_t>(0);

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t num_slices = get_compile_time_arg_val(2);
    constexpr uint32_t k_splits = get_compile_time_arg_val(3);

    constexpr auto output_accessor_args = TensorAccessorArgs<4>();
    const auto output_accessor = TensorAccessor(output_accessor_args, output_addr);

    constexpr uint32_t cb_slices_out = 16;
    const uint32_t tile_bytes = get_local_cb_interface(cb_slices_out).fifo_page_size;
    Noc noc;
    DataflowBuffer slices_out_cb(cb_slices_out);

#if SPLIT_K
    constexpr uint32_t cb_colmax_local = 1;
    constexpr uint32_t cb_colmax_gather = 2;
    constexpr uint32_t cb_colmax_global = 3;

    const uint32_t flat_col = get_arg_val<uint32_t>(1);
    const uint32_t k_start = get_arg_val<uint32_t>(2);
    const uint32_t local_k_tiles = get_arg_val<uint32_t>(3);
    const uint32_t split_idx = get_arg_val<uint32_t>(4);

    const uint32_t fp32_tile_bytes = get_local_cb_interface(cb_colmax_local).fifo_page_size;
    const uint32_t colmax_gather_base =
        get_local_cb_interface(cb_colmax_gather).fifo_limit - get_local_cb_interface(cb_colmax_gather).fifo_size;
    const uint32_t colmax_global_base =
        get_local_cb_interface(cb_colmax_global).fifo_limit - get_local_cb_interface(cb_colmax_global).fifo_size;

    const uint32_t sem_gather_addr = get_semaphore(0);
    const uint32_t sem_bcast_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* sem_gather_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_gather_addr);
    volatile tt_l1_ptr uint32_t* sem_bcast_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_bcast_addr);

    if (split_idx == 0) {
        // Leader: gather local colmax from all (k_splits - 1) workers, then broadcast global colmax back.
        DataflowBuffer colmax_gather_cb(cb_colmax_gather);
        DataflowBuffer colmax_global_cb(cb_colmax_global);

        colmax_gather_cb.reserve_back(k_splits - 1);
        noc_semaphore_wait_min(sem_gather_ptr, k_splits - 1);
        // Reset gather semaphore before releasing workers (race-free across back-to-back trace replays).
        noc_semaphore_set(sem_gather_ptr, 0);
        colmax_gather_cb.push_back(k_splits - 1);

        colmax_global_cb.wait_front(1);
        const uint32_t global_src_addr = get_read_ptr(cb_colmax_global);
        for (uint32_t peer = 1; peer < k_splits; ++peer) {
            const uint32_t peer_x = get_arg_val<uint32_t>(5 + 2 * (peer - 1));
            const uint32_t peer_y = get_arg_val<uint32_t>(6 + 2 * (peer - 1));
            noc_async_write(global_src_addr, get_noc_addr(peer_x, peer_y, colmax_global_base), fp32_tile_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t peer = 1; peer < k_splits; ++peer) {
            const uint32_t peer_x = get_arg_val<uint32_t>(5 + 2 * (peer - 1));
            const uint32_t peer_y = get_arg_val<uint32_t>(6 + 2 * (peer - 1));
            noc_semaphore_inc(get_noc_addr(peer_x, peer_y, sem_bcast_addr), 1);
        }
        noc_async_atomic_barrier();
        colmax_global_cb.pop_front(1);
    } else {
        // Worker: push local colmax tile into leader's gather slot, then wait for broadcast global colmax.
        const uint32_t leader_x = get_arg_val<uint32_t>(5);
        const uint32_t leader_y = get_arg_val<uint32_t>(6);
        DataflowBuffer colmax_local_cb(cb_colmax_local);
        DataflowBuffer colmax_global_cb(cb_colmax_global);

        colmax_local_cb.wait_front(1);
        const uint32_t local_src_addr = get_read_ptr(cb_colmax_local);
        const uint64_t dst_noc_addr =
            get_noc_addr(leader_x, leader_y, colmax_gather_base + (split_idx - 1) * fp32_tile_bytes);
        noc_async_write(local_src_addr, dst_noc_addr, fp32_tile_bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(leader_x, leader_y, sem_gather_addr), 1);
        noc_async_atomic_barrier();
        colmax_local_cb.pop_front(1);

        colmax_global_cb.reserve_back(1);
        noc_semaphore_wait_min(sem_bcast_ptr, 1);
        noc_semaphore_set(sem_bcast_ptr, 0);
        colmax_global_cb.push_back(1);
    }

    const uint32_t batch = flat_col / n_tiles;
    const uint32_t col = flat_col % n_tiles;
    const uint32_t batch_base = batch * num_slices * k_tiles * n_tiles + col;

    for (uint32_t k_off = 0; k_off < local_k_tiles; ++k_off) {
        const uint32_t k_tile = k_start + k_off;
        slices_out_cb.wait_front(num_slices);
        for (uint32_t slice_idx = 0; slice_idx < num_slices; ++slice_idx) {
            const uint32_t page_id = batch_base + (slice_idx * k_tiles + k_tile) * n_tiles;
            noc.async_write(
                slices_out_cb,
                output_accessor,
                tile_bytes,
                {.offset_bytes = slice_idx * tile_bytes},
                {.page_id = page_id});
        }
        noc.async_writes_flushed();
        slices_out_cb.pop_front(num_slices);
    }
    noc.async_write_barrier();
#else
    (void)k_splits;
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(2);

    for (uint32_t col_idx = 0; col_idx < num_col_tiles; ++col_idx) {
        const uint32_t flat_col = col_start + col_idx;
        const uint32_t batch = flat_col / n_tiles;
        const uint32_t col = flat_col % n_tiles;
        const uint32_t batch_base = batch * num_slices * k_tiles * n_tiles + col;

        for (uint32_t k_tile = 0; k_tile < k_tiles; ++k_tile) {
            slices_out_cb.wait_front(num_slices);
            for (uint32_t slice_idx = 0; slice_idx < num_slices; ++slice_idx) {
                const uint32_t page_id = batch_base + (slice_idx * k_tiles + k_tile) * n_tiles;
                noc.async_write(
                    slices_out_cb,
                    output_accessor,
                    tile_bytes,
                    {.offset_bytes = slice_idx * tile_bytes},
                    {.page_id = page_id});
            }
            noc.async_writes_flushed();
            slices_out_cb.pop_front(num_slices);
        }
    }
    noc.async_write_barrier();
#endif
}
