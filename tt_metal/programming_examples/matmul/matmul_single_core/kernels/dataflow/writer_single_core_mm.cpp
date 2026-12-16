// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    // Output dimensions in tiles (compile-time arguments)
    constexpr uint32_t Mt = get_arg(args::Mt);
    constexpr uint32_t Nt = get_arg(args::Nt);

    // The output matrix (a tensor in TILE layout) and the dataflow buffer the results arrive in.
    TensorAccessor c(tensor::c);
    DataflowBuffer out(dfb::out);
    const uint32_t tile_size_bytes = out.get_entry_size();

    Noc noc;

    // Loop through the matrix dimensions Mt and Nt. The compute kernel generates C's tiles C=A*B, MN=MK*KN,
    // in row major order, we just read them from the dataflow buffer and write them out to DRAM
    for (uint32_t m = 0; m < Mt; ++m) {
        for (uint32_t n = 0; n < Nt; ++n) {
            // Wait for the matrix multiplication kernel to produce an output
            out.wait_front(1);
            // Write the output tile to DRAM.
            noc.async_write(out, c, tile_size_bytes, {}, {.page_id = m * Nt + n});
            noc.async_write_barrier();  // This will wait until the write is done. As an alternative,
                                        // async_writes_flushed() can be faster because it waits
                                        // until the write request is sent. In that case, you have to
                                        // use async_write_barrier() at least once at the end of
                                        // data movement kernel to make sure all writes are done.
            out.pop_front(1);
        }
    }
}
