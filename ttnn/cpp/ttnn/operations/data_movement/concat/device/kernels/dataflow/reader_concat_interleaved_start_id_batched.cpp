// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// KEEP IN SYNC WITH reader_concat_interleaved_start_id.cpp, the per-tile form this file forks so that WH/BH keep
// their binary. The walk over the inputs and the argument set are the same; the difference is one reserve, one
// read barrier and one push per batch of consecutive tiles of an input instead of per tile. A batch is laid out
// by stepping one address from the ring's write pointer, so it also ends where the ring wraps; the kernel tracks
// its position in the ring for that, starting from the ring's first entry at launch.

#include <stdint.h>
#include <utility>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"
#include "ttnn/operations/data_movement/concat/device/kernels/dataflow/concat_reader_common.hpp"

// Reads num_tiles tiles into the bound Dataflow Buffer in L1, taking them round-robin from the
// inputs: num_tiles_per_block[t] tiles from input t, then the next input.
// Expects n input tensor bindings, reached positionally through the `inputs` binding sequence.
void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t start_tensor = get_arg(args::start_tensor);
    const uint32_t start_tensor_id = get_arg(args::start_tensor_id);

    // The tensor binding sequence carries its own length, so the host passes no tensor count.
    constexpr uint32_t num_tensors = std::tuple_size_v<decltype(tensor::inputs)>;
    constexpr auto tensor_indices = std::make_integer_sequence<uint32_t, num_tensors>();

    // Two num_tensors-element runtime vararg blocks, in the order the host supplies them:
    // num_tiles_per_block first, then each input's first tile id on this core. They are read when
    // needed instead of being copied to per-input stack arrays: with many inputs, per-input stack
    // objects overflow the small kernel stack (8 KB shared with TLS per DM core on Quasar).
    constexpr uint32_t tile_id_per_tensor_offset = num_tensors;

    DataflowBuffer dfb_in(dfb::in);
    // The tile size comes off the buffer object; the legacy free function took a circular-buffer
    // index, which no longer exists. Read after the buffer is constructed, since the value is not a
    // constant expression and so takes the member-getter form.
    const uint32_t tile_size_bytes = dfb_in.get_tile_size();
    const uint32_t entry_bytes = dfb_in.get_entry_size();
    Noc noc;

    constexpr uint32_t tiles_per_batch = get_arg(args::tiles_per_batch);
    constexpr uint32_t ring_entries = get_arg(args::ring_entries);
    uint32_t ring_pos = 0;
    concat_reader::RoundRobinCursor cursor(start_tensor, start_tensor_id);
    uint32_t tiles_left = num_tiles;
    while (tiles_left > 0) {
        const uint32_t num_tiles_per_block = get_vararg(cursor.tensor);
        const uint32_t page_id =
            get_vararg(tile_id_per_tensor_offset + cursor.tensor) + cursor.pages_already_read(num_tiles_per_block);

        uint32_t tiles_to_read = num_tiles_per_block - cursor.id_in_block;
        if (tiles_to_read > tiles_left) {
            tiles_to_read = tiles_left;
        }
        concat_reader::with_input(cursor.tensor, tensor_indices, [&](auto I) {
            const auto accessor = TensorAccessor(std::get<decltype(I)::value>(tensor::inputs));
            uint32_t page = page_id;
            for (uint32_t left = tiles_to_read; left != 0;) {
                uint32_t n = left < tiles_per_batch ? left : tiles_per_batch;
                const uint32_t to_ring_end = ring_entries - ring_pos;
                if (n > to_ring_end) {
                    n = to_ring_end;
                }
                dfb_in.reserve_back(n);
                uint32_t l1_write_addr = dfb_in.get_write_ptr();
                for (uint32_t t = 0; t < n; ++t) {
                    noc.async_read(
                        accessor, CoreLocalMem<uint8_t>(l1_write_addr), tile_size_bytes, {.page_id = page + t}, {});
                    l1_write_addr += entry_bytes;
                }
                noc.async_read_barrier();
                dfb_in.push_back(n);
                page += n;
                left -= n;
                ring_pos += n;
                if (ring_pos == ring_entries) {
                    ring_pos = 0;
                }
            }
        });
        tiles_left -= tiles_to_read;
        cursor.advance(tiles_to_read, num_tiles_per_block, num_tensors);
    }
}
