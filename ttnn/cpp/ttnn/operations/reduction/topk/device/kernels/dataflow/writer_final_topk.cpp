// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/tensor/noc_traits.h"
#ifdef TOPK_PREFETCHER_SIGNAL_ADDR
#include "api/dataflow/tensor_prefetcher_signal.h"
#endif
#include "experimental/kernel_args.h"

void kernel_main() {
    // Compile time args
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Kt = get_arg(args::Kt);

    // Memory transfer configuration
    constexpr uint32_t onetile = 1;

    // DRAM tensor accessors for interleaved output format
    const auto interleaved_accessor0 = TensorAccessor(tensor::values);
    const auto interleaved_accessor1 = TensorAccessor(tensor::indices);

    const Noc noc;
    DataflowBuffer values_dfb(dfb::values);
    DataflowBuffer indices_dfb(dfb::indices);
    const uint32_t tile_bytes_val = values_dfb.get_entry_size();
    const uint32_t tile_bytes_idx = indices_dfb.get_entry_size();

    // Process each height row sequentially, writing Kt tiles of TopK results
    for (uint32_t j = 0; j < Ht; ++j) {
        // Write the final globally optimal TopK values for this height row
        for (uint32_t i = 0; i < Kt; ++i) {
            values_dfb.wait_front(onetile);
            noc.async_write(
                values_dfb, interleaved_accessor0, tile_bytes_val, {.offset_bytes = 0}, {.page_id = (j * Kt) + i});
            noc.async_write_barrier();
            values_dfb.pop_front(onetile);
        }  // i loop

        // Write the corresponding original indices for the TopK values
        for (uint32_t i = 0; i < Kt; ++i) {
            indices_dfb.wait_front(onetile);
            noc.async_write(
                indices_dfb, interleaved_accessor1, tile_bytes_idx, {.offset_bytes = 0}, {.page_id = (j * Kt) + i});
            noc.async_write_barrier();
            indices_dfb.pop_front(onetile);
        }  // i loop
    }  // j loop

#ifdef TOPK_PREFETCHER_SIGNAL_ADDR
    // ttnn.topk(..., prefetcher_signal_id=...): this is the only core that writes the outputs, and every
    // write above was barriered, so the indices have landed. Raise the Tensor prefetcher op signal now, so a
    // request waiting on it can read the indices (e.g. as an index-list group selector).
    experimental::tensor_prefetcher_signal(TOPK_PREFETCHER_SIGNAL_ADDR);
    noc.async_atomic_barrier();
#endif
}
