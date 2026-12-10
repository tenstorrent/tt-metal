// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Dual-output interleaved tile writer. Consumes one tile per output CB per iteration
// and writes it to the corresponding output buffer at the same tile_id.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t num_tiles = get_arg(args::num_tiles);
    const uint32_t start_id = get_arg(args::start_id);

    Noc noc;
    DataflowBuffer dfb0(dfb::input_grad);
    DataflowBuffer dfb1(dfb::other_grad);

    const uint32_t tile_bytes_0 = dfb0.get_entry_size();
    const uint32_t tile_bytes_1 = dfb1.get_entry_size();
    const auto s0 = TensorAccessor(tensor::input_grad);
    const auto s1 = TensorAccessor(tensor::other_grad);
    constexpr uint32_t onetile = 1;

    const uint32_t end_id = start_id + num_tiles;
    for (uint32_t tile_id = start_id; tile_id < end_id; ++tile_id) {
        dfb0.wait_front(onetile);
        noc.async_write(dfb0, s0, tile_bytes_0, {}, {.page_id = tile_id});

        dfb1.wait_front(onetile);
        noc.async_write(dfb1, s1, tile_bytes_1, {}, {.page_id = tile_id});

        noc.async_writes_flushed();
        dfb0.pop_front(onetile);
        dfb1.pop_front(onetile);
    }
    noc.async_write_barrier();
}
