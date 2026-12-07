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
    const uint32_t col_start = get_arg_val<uint32_t>(1);
    const uint32_t num_col_tiles = get_arg_val<uint32_t>(2);

    if (num_col_tiles == 0) {
        return;
    }

    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t num_slices = get_compile_time_arg_val(2);

    constexpr auto output_accessor_args = TensorAccessorArgs<3>();
    const auto output_accessor = TensorAccessor(output_accessor_args, output_addr);

    constexpr uint32_t cb_slices_out = 16;
    const uint32_t tile_bytes = get_local_cb_interface(cb_slices_out).fifo_page_size;
    Noc noc;
    DataflowBuffer slices_out_cb(cb_slices_out);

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
}
