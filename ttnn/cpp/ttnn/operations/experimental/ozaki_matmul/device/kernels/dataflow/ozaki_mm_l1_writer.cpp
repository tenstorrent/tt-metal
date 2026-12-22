// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    // Per-core workload and output buffer address.
    const uint32_t output_addr = get_arg_val<uint32_t>(0);
    const uint32_t row_start = get_arg_val<uint32_t>(1);
    const uint32_t num_row_tiles = get_arg_val<uint32_t>(2);
    const uint32_t col_start = get_arg_val<uint32_t>(3);
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(4);

    // Shape and slicing parameters.
    constexpr uint32_t k_tiles_total = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles_total = get_compile_time_arg_val(1);
    constexpr uint32_t num_slices_a = get_compile_time_arg_val(2);
    constexpr uint32_t k_tiles_to_slice = get_compile_time_arg_val(3);
    constexpr uint32_t max_col_tiles = get_compile_time_arg_val(4);
    constexpr uint32_t m_block_tiles = get_compile_time_arg_val(5);

    constexpr auto output_accessor_args = TensorAccessorArgs<6>();
    const auto output_accessor = TensorAccessor(output_accessor_args, output_addr);

    constexpr uint32_t cb_output = 16;
    const uint32_t output_tile_bytes = get_local_cb_interface(cb_output).fifo_page_size;
    Noc noc;
    DataflowBuffer output_cb(cb_output);

#if USE_KSPLIT
    constexpr uint32_t cb_a_slices_all = 2;
    constexpr uint32_t cb_a_slices_local = 11;

    const uint32_t col_group_idx = get_arg_val<uint32_t>(5);
    const uint32_t num_col_groups = get_arg_val<uint32_t>(6);

    // Semaphore 0 (`free_sem`): incremented locally by peer readers when their `cb_a_slices_all` slot is ready.
    // Semaphore 1 (`data_sem`): incremented on each peer after our K-slice segment is written to its L1.
    Semaphore free_sem(0);
    Semaphore data_sem(1);

    DataflowBuffer a_slices_local_cb(cb_a_slices_local);
    const uint32_t slice_tile_bytes = get_local_cb_interface(cb_a_slices_all).fifo_page_size;

    // Immutable L1 base address of double-buffered `cb_a_slices_all` (identical on every core in the row-group).
    const uint32_t gathered_cb_base =
        get_local_cb_interface(cb_a_slices_all).fifo_limit - get_local_cb_interface(cb_a_slices_all).fifo_size;
    const uint32_t gathered_slot_bytes = num_slices_a * m_block_tiles * k_tiles_total * slice_tile_bytes;
    const uint32_t local_segment_bytes = k_tiles_to_slice * slice_tile_bytes;
#else
    (void)k_tiles_total;
    (void)num_slices_a;
    (void)k_tiles_to_slice;
#endif

    uint32_t block_idx = 0;
    for (uint32_t row_idx = 0; row_idx < num_row_tiles; row_idx += m_block_tiles, ++block_idx) {
        const uint32_t cur_m =
            (num_row_tiles - row_idx < m_block_tiles) ? (num_row_tiles - row_idx) : m_block_tiles;

#if USE_KSPLIT
        // Wait for our locally sliced K-segment and for every peer reader in the row-group to reserve
        // its double-buffered `cb_a_slices_all` slot, then broadcast our K-segment to all peers (including self).
        a_slices_local_cb.wait_front(num_slices_a * m_block_tiles * k_tiles_to_slice);
        const uint32_t local_src_addr = get_read_ptr(cb_a_slices_local);
        free_sem.wait_min(num_col_groups * (block_idx + 1));

        const uint32_t peer_slot_addr = gathered_cb_base + (block_idx & 1u) * gathered_slot_bytes;
        for (uint32_t peer_idx = 0; peer_idx < num_col_groups; ++peer_idx) {
            const uint32_t peer_x = get_arg_val<uint32_t>(7 + 2 * peer_idx);
            const uint32_t peer_y = get_arg_val<uint32_t>(8 + 2 * peer_idx);
            for (uint32_t slice_idx = 0; slice_idx < num_slices_a; ++slice_idx) {
                for (uint32_t m_off = 0; m_off < cur_m; ++m_off) {
                    const uint32_t src_addr =
                        local_src_addr + (slice_idx * m_block_tiles + m_off) * local_segment_bytes;
                    const uint32_t dst_offset_tiles =
                        (slice_idx * m_block_tiles + m_off) * k_tiles_total + col_group_idx * k_tiles_to_slice;
                    noc.async_write(
                        CoreLocalMem<uint32_t>(src_addr),
                        UnicastEndpoint{},
                        local_segment_bytes,
                        {},
                        {.noc_x = peer_x,
                         .noc_y = peer_y,
                         .addr = peer_slot_addr + dst_offset_tiles * slice_tile_bytes});
                }
            }
        }
        noc.async_write_barrier();

        // Notify every peer in the row-group that our K-segment has landed in its L1 slot.
        for (uint32_t peer_idx = 0; peer_idx < num_col_groups; ++peer_idx) {
            const uint32_t peer_x = get_arg_val<uint32_t>(7 + 2 * peer_idx);
            const uint32_t peer_y = get_arg_val<uint32_t>(8 + 2 * peer_idx);
            data_sem.up(noc, peer_x, peer_y, 1);
        }
        a_slices_local_cb.pop_front(num_slices_a * m_block_tiles * k_tiles_to_slice);
        noc.async_atomic_barrier();
#else
        (void)block_idx;
#endif

        // Write completed FP32 output tiles for up to `m_block_tiles` rows back to DRAM.
        output_cb.wait_front(m_block_tiles * max_col_tiles);
        for (uint32_t m_off = 0; m_off < cur_m; ++m_off) {
            const uint32_t global_row = row_start + row_idx + m_off;
            for (uint32_t col_offset = 0; col_offset < num_col_tiles; ++col_offset) {
                noc.async_write(
                    output_cb,
                    output_accessor,
                    output_tile_bytes,
                    {.offset_bytes = (m_off * max_col_tiles + col_offset) * output_tile_bytes},
                    {.page_id = global_row * n_tiles_total + col_start + col_offset});
            }
        }
        noc.async_writes_flushed();
        output_cb.pop_front(m_block_tiles * max_col_tiles);
    }
    noc.async_write_barrier();
}
