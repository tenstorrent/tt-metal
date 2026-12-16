// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Compile-time argument set by the host (KernelSpec::compile_time_args).
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);

    // Accessors for the input tensors. Consider these the pointers to the interleaved tensors: the tensors' addresses
    // and page layout (one tile per page) come from the kernel's tensor bindings.
    TensorAccessor a(tensor::a);
    TensorAccessor b(tensor::b);

    // The dataflow buffers to read the tiles into
    DataflowBuffer in0(dfb::in0);
    DataflowBuffer in1(dfb::in1);

    // The entry size of the DFBs. The host sized the entries to one tile, which is also the tensors' page size.
    const uint32_t tile_size_bytes = in0.get_entry_size();

    Noc noc;

    // Loop over all the tiles and read them into the dataflow buffers
    for (uint32_t i = 0; i < n_tiles; i++) {
        // First make sure there is space in the dataflow buffers to be written to.
        in0.reserve_back(1);
        in1.reserve_back(1);  // wait until we have 1 free slot. This blocks if the
                              // other kernels cannot consume the tiles fast enough.
                              // Deciding how large the buffer should be is a tradeoff.
        // read the tile into the dataflow buffer
        noc.async_read(a, in0, tile_size_bytes, {.page_id = i}, {});
        // We can overlap async reads and writes to reduce the data movement overhead.
        noc.async_read(b, in1, tile_size_bytes, {.page_id = i}, {});

        noc.async_read_barrier();  // Wait until tile reads are done
        in0.push_back(1);
        in1.push_back(1);  // mark the tiles as ready. From this point forward kernels
                           // calling `wait_front` will see this tile
    }
}
