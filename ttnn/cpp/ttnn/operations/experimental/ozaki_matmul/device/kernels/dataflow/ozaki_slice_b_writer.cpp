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
    const uint32_t tile_start = get_arg_val<uint32_t>(1);
    const uint32_t num_tiles = get_arg_val<uint32_t>(2);

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t num_slices = get_compile_time_arg_val(2);

    constexpr auto output_accessor_args = TensorAccessorArgs<3>();
    const auto output_accessor = TensorAccessor(output_accessor_args, output_addr);

    constexpr uint32_t cb_slices_out = 16;
    constexpr uint32_t kOutCbSlots = 8u;
    constexpr uint32_t kWriteBatch = 4u;
    const uint32_t tile_bytes = get_local_cb_interface(cb_slices_out).fifo_page_size;

    Noc noc;
    DataflowBuffer slices_out_cb(cb_slices_out);

    const uint32_t tiles_per_batch = k_tiles * n_tiles;
    const uint32_t out_tiles_per_batch = num_slices * tiles_per_batch;

    uint32_t rd_slot = 0;
    uint32_t tile_off = 0;
    while (tile_off < num_tiles) {
        const uint32_t remaining = num_tiles - tile_off;
        const uint32_t contiguous_to_end = kOutCbSlots - rd_slot;
        uint32_t batch_cnt = (remaining < kWriteBatch) ? remaining : kWriteBatch;
        if (contiguous_to_end < batch_cnt) {
            batch_cnt = contiguous_to_end;
        }

        const uint32_t pages = batch_cnt * num_slices;
        slices_out_cb.wait_front(pages);
        for (uint32_t i = 0; i < batch_cnt; ++i) {
            const uint32_t flat_t = tile_start + tile_off + i;
            const uint32_t batch = flat_t / tiles_per_batch;
            const uint32_t rem = flat_t - batch * tiles_per_batch;
            const uint32_t k_tile = rem / n_tiles;
            const uint32_t col = rem - k_tile * n_tiles;
            const uint32_t base_page = batch * out_tiles_per_batch + k_tile * n_tiles + col;

            for (uint32_t slice_idx = 0; slice_idx < num_slices; ++slice_idx) {
                const uint32_t page_id = base_page + slice_idx * tiles_per_batch;
                noc.async_write(
                    slices_out_cb,
                    output_accessor,
                    tile_bytes,
                    {.offset_bytes = (i * num_slices + slice_idx) * tile_bytes},
                    {.page_id = page_id});
            }
        }
        noc.async_writes_flushed();
        slices_out_cb.pop_front(pages);

        rd_slot = (rd_slot + batch_cnt) & (kOutCbSlots - 1u);
        tile_off += batch_cnt;
    }
    noc.async_write_barrier();
}
