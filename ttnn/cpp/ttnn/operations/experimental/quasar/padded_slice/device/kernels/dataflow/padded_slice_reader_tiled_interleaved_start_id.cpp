// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Quasar (Metal-2) tiled padded_slice reader. Forked from the shared experimental/padded_slice Metal-2
// reader; the only change is that the per-dim tile counter lives in a local array rather than a scratchpad.
//   * input tiles -> bound DataflowBuffer `dfb::in` (produced here, untilized by the compute kernel).
//   * source      -> bound TensorAccessor `tensor::src` (the interleaved tiled input).
//   * per-dim geometry (num_unpadded/num_padded/id_per_dim seed) -> positional runtime varargs.
// Tiles past this core's share of the row are skipped (left as whatever the DFB held), as in the shared op.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_tiles_per_row = get_arg(args::num_tiles_per_row);

    const uint32_t num_dims = get_arg(args::num_dims);
    const uint32_t start_id = get_arg(args::start_id);
    const uint32_t num_tiles_per_core = get_arg(args::num_tiles_per_core);
    const uint32_t num_tiles_per_barrier = get_arg(args::num_tiles_per_barrier);
    const uint32_t num_tiles_per_row_this_core = get_arg(args::num_tiles_per_row_this_core);

    // Positional runtime varargs: [ num_unpadded[0..num_dims) , num_padded[0..num_dims) ,
    //   id_per_dim[0..num_dims) ]. id_per_dim is advanced as the read walks the input, so all three are
    //   copied into local arrays (the host rejects ranks other than 4).
    constexpr uint32_t MAX_RANK = 8;
    uint32_t num_unpadded_sticks[MAX_RANK];
    uint32_t num_padded_sticks[MAX_RANK];
    uint32_t id_per_dim[MAX_RANK];
    for (uint32_t j = 0; j < num_dims; ++j) {
        num_unpadded_sticks[j] = get_vararg(j);
        num_padded_sticks[j] = get_vararg(num_dims + j);
        id_per_dim[j] = get_vararg(2 * num_dims + j);
    }

    const auto s0 = TensorAccessor(tensor::src);
    const uint32_t extra_tiles_per_row = num_tiles_per_row - num_tiles_per_row_this_core;

    Noc noc;
    DataflowBuffer dfb_in(dfb::in);
    const uint32_t tile_size = dfb_in.get_tile_size();

    uint32_t src_stick_id = start_id;
    uint32_t tiles_read = 0;
    while (tiles_read < num_tiles_per_core) {
        dfb_in.reserve_back(num_tiles_per_barrier);
        uint32_t l1_offset = 0;
        for (uint32_t i = 0; i < num_tiles_per_barrier and tiles_read < num_tiles_per_core; ++i) {
            tiles_read++;
            if (id_per_dim[0] < (num_unpadded_sticks[0] - extra_tiles_per_row)) {
                noc.async_read(s0, dfb_in, tile_size, {.page_id = src_stick_id}, {.offset_bytes = l1_offset});
            }
            l1_offset += tile_size;
            src_stick_id++;

            for (uint32_t j = 0; j < num_dims; j++) {
                id_per_dim[j]++;
                if (id_per_dim[j] == num_unpadded_sticks[j]) {
                    id_per_dim[j] = 0;
                    src_stick_id += num_padded_sticks[j];
                } else {
                    break;
                }
            }
        }
        noc.async_read_barrier();
        dfb_in.push_back(num_tiles_per_barrier);
    }
}
