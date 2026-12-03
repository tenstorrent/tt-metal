// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar (Metal-2) tiled padded_slice writer. Forked from the shared experimental/padded_slice Metal-2
// writer. The shared writer binds the output shard and the padding row as dataflow buffers it both fills
// and drains, which Quasar does not allow for a data-movement kernel. Here:
//   * untilized rows -> bound DataflowBuffer `dfb::untilized` (consumed here).
//   * output shard   -> bound tensor `tensor::out`, written through its node-local L1 region
//                       (LocalTensorAccessor) with NoC self-reads.
//   * padding row    -> node-local Scratchpad `scratch::zero`, zeroed once (under a lock, so the zeros reach
//                       L1 before the NoC reads them) and copied into each row's channel tail.
//   * per-dim geometry (output_coord seed, output_start_in_input, output_end) -> runtime array args.

#include <stdint.h>
#include <algorithm>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/local_tensor_accessor.h"
#include "api/tensor/noc_traits.h"
#include "api/tile_constants.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t is_non_aligned = get_arg(args::is_non_aligned);
    constexpr uint32_t num_dims = get_arg(args::num_dims);
    constexpr uint32_t output_elem_size = get_arg(args::output_elem_size);
    constexpr uint32_t output_row_size_bytes = get_arg(args::output_row_size_bytes);
    constexpr uint32_t l1_alignment = get_arg(args::l1_alignment);
    constexpr uint32_t tile_height = tt::constants::TILE_HEIGHT;

    const uint32_t total_num_tiles = get_arg(args::total_num_tiles);
    const uint32_t num_tiles_per_read = get_arg(args::num_tiles_per_read);
    const uint32_t num_sticks_this_core = get_arg(args::num_sticks_this_core);
    const uint32_t padded_channels_elems = get_arg(args::padded_channels_elems);
    const uint32_t misalignment = get_arg(args::misalignment);

    // output_coord is advanced as the write walks the output, so it is copied into a local array.
    const auto output_start_in_input = get_arg(args::output_start_in_input);
    const auto output_end = get_arg(args::output_end);
    uint32_t output_coord[num_dims];
    for (uint32_t j = 0; j < num_dims; ++j) {
        output_coord[j] = get_arg(args::output_coord)[j];
    }

    Noc noc;
    DataflowBuffer dfb_untilized(dfb::untilized);
    LocalTensorAccessor<uint8_t> out_shard(tensor::out);
    Scratchpad<volatile uint8_t> zero_buf(scratch::zero);  // NB: local must not be named `zero` (shadows scratch::zero)

    const uint32_t tile_size = dfb_untilized.get_tile_size();
    const uint32_t read_size = tile_size * num_tiles_per_read;
    const uint32_t block_row_size = read_size / tile_height;
    const uint32_t padded_channels_bytes = padded_channels_elems * output_elem_size;

    if (padded_channels_bytes > 0) {
        const auto zero_lock = zero_buf.scoped_lock(0, zero_buf.size());
        for (uint32_t i = 0; i < zero_buf.size(); ++i) {
            zero_buf[i] = 0;
        }
    }

    const uint32_t output_end_width_in_input = output_end[1] + output_start_in_input[1];
    uint32_t write_offset = 0;
    uint32_t rows_remaining = num_sticks_this_core;
    uint32_t tiles_read = 0;
    UnicastEndpoint self_ep;
    // Source address for a NoC read from this node's own L1 (NOC 0 and NOC 1 use different coordinates).
    const uint8_t noc_id = noc.get_noc_id();
    auto self_src = [noc_id](uint32_t addr) {
        return noc_traits_t<UnicastEndpoint>::src_args_type{.noc_x = my_x[noc_id], .noc_y = my_y[noc_id], .addr = addr};
    };
    while (tiles_read < total_num_tiles && rows_remaining > 0) {
        const uint32_t width_start_in_input = output_start_in_input[1] + output_coord[1];
        const uint32_t width_tile_start_in_input = width_start_in_input - (width_start_in_input % tile_height);
        const uint32_t width_tile_end_in_input = width_tile_start_in_input + tile_height;

        const uint32_t read_start_offset = width_start_in_input - width_tile_start_in_input;
        uint32_t read_rows_size = tile_height - read_start_offset;
        if (width_tile_end_in_input > output_end_width_in_input) {
            read_rows_size -= (width_tile_end_in_input - output_end_width_in_input);
        }
        read_rows_size = std::min(read_rows_size, rows_remaining);
        rows_remaining -= read_rows_size;

        dfb_untilized.wait_front(num_tiles_per_read);
        const uint32_t noc_read_src_base = dfb_untilized.get_read_ptr() + read_start_offset * block_row_size;

        if constexpr (is_non_aligned) {
            uint32_t current_src_l1 = noc_read_src_base;
            uint32_t current_write_offset = write_offset;
            for (uint32_t row = 0; row < read_rows_size; row++) {
                noc.async_read(
                    self_ep,
                    out_shard,
                    output_row_size_bytes,
                    self_src(current_src_l1 + misalignment),
                    {.offset_bytes = current_write_offset});
                current_src_l1 += block_row_size;
                current_write_offset += output_row_size_bytes;
            }
        } else {
            noc.async_read(
                self_ep,
                out_shard,
                read_rows_size * block_row_size,
                self_src(noc_read_src_base),
                {.offset_bytes = write_offset});
        }
        if (padded_channels_bytes > 0) {
            // The zero row starts at the same L1 misalignment as the tail it fills.
            const uint32_t zero_src_off = (output_row_size_bytes - padded_channels_bytes) % l1_alignment;
            uint32_t pad_write_offset = write_offset + output_row_size_bytes - padded_channels_bytes;
            for (uint32_t row_index = 0; row_index < read_rows_size; row_index++) {
                noc.async_read(
                    zero_buf,
                    out_shard,
                    padded_channels_bytes,
                    {.offset_bytes = zero_src_off},
                    {.offset_bytes = pad_write_offset});
                pad_write_offset += output_row_size_bytes;
            }
        }
        noc.async_read_barrier();

        write_offset += read_rows_size * output_row_size_bytes;
        dfb_untilized.pop_front(num_tiles_per_read);
        tiles_read += num_tiles_per_read;

        // output_coord tracks the current position in the output tensor: advance it by the rows just written,
        // carrying into the next dimension when a dimension wraps.
        output_coord[1] += read_rows_size;
        for (uint32_t index = 1; index < num_dims - 1; index++) {
            if (output_coord[index] >= output_end[index]) {
                output_coord[index] = 0;
                output_coord[index + 1] += 1;
            }
        }
    }
    // The host's tile count can include a tile row past this core's last output row (when the core's rows
    // start part way into a tile). Quasar requires every pushed entry to be popped before the kernel exits,
    // so drop any rows the loop above didn't need.
    while (tiles_read < total_num_tiles) {
        dfb_untilized.wait_front(num_tiles_per_read);
        dfb_untilized.pop_front(num_tiles_per_read);
        tiles_read += num_tiles_per_read;
    }
    noc.async_read_barrier();
}
