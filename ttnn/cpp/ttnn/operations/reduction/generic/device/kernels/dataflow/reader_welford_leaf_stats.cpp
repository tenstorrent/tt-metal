// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Streams the FP32 (mean, variance) leaf tiles of the wide-tensor Welford path to the merge kernel. The tiles of a row
// are consecutive pages. Pages are read `batch` at a time (one NoC barrier per batch); the input buffer holds two
// batches, and `batch` divides it, so a reservation never straddles the end of the buffer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const std::uint32_t num_tiles = get_arg(args::num_tiles);
    const std::uint32_t start_id = get_arg(args::start_id);
    constexpr std::uint32_t batch = get_arg(args::batch);

    DataflowBuffer dfb_in(dfb::in);
    const std::uint32_t tile_bytes = dfb_in.get_entry_size();
    const auto tensor_accessor = TensorAccessor(tensor::src);
    const Noc noc;

    for (std::uint32_t t = 0; t < num_tiles; t += batch) {
        const std::uint32_t n = (num_tiles - t) < batch ? (num_tiles - t) : batch;
        dfb_in.reserve_back(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            noc.async_read(
                tensor_accessor, dfb_in, tile_bytes, {.page_id = start_id + t + i}, {.offset_bytes = i * tile_bytes});
        }
        noc.async_read_barrier();
        dfb_in.push_back(n);
    }
}
