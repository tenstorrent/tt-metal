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
    // Runtime args
    const uint32_t id = get_arg(args::id);
    const uint32_t work_per_core = get_arg(args::work_per_core);

    // Compile time args
    constexpr uint32_t Ht = get_arg(args::Ht);
    constexpr uint32_t Kt = get_arg(args::Kt);
    constexpr uint32_t total_number_of_cores = get_arg(args::total_number_of_cores);

    // Constants
    constexpr uint32_t onetile = 1;

    // Tensor config
    const auto values_tensor_accessor = TensorAccessor(tensor::values);
    const auto indices_tensor_accessor = TensorAccessor(tensor::indices);

    const Noc noc;
    DataflowBuffer values_dfb(dfb::values);
    DataflowBuffer indices_dfb(dfb::indices);
    const uint32_t tile_bytes_val = values_dfb.get_entry_size();
    const uint32_t tile_bytes_idx = indices_dfb.get_entry_size();

    // Get Kt rows of values and then Kt rows of indices from compute kernel
    for (uint32_t core_loop = 0; core_loop < work_per_core; core_loop++) {
        const uint32_t row = id + (core_loop * total_number_of_cores);

        // TopK values
        for (uint32_t k = 0; k < Kt; ++k) {
            values_dfb.wait_front(onetile);
            noc.async_write(
                values_dfb, values_tensor_accessor, tile_bytes_val, {.offset_bytes = 0}, {.page_id = (row * Kt) + k});
            noc.async_write_barrier();
            values_dfb.pop_front(onetile);
        }  // k loop

        // TopK indices
        for (uint32_t k = 0; k < Kt; ++k) {
            indices_dfb.wait_front(onetile);
            noc.async_write(
                indices_dfb, indices_tensor_accessor, tile_bytes_idx, {.offset_bytes = 0}, {.page_id = (row * Kt) + k});
            noc.async_write_barrier();
            indices_dfb.pop_front(onetile);
        }  // k loop
    }  // core_loop loop

#ifdef TOPK_PREFETCHER_SIGNAL_ADDR
    // ttnn.topk(..., prefetcher_signal_id=...): this is the only core that writes the outputs, and every
    // write above was barriered, so the indices have landed. Raise the Tensor prefetcher op signal now, so a
    // request waiting on it can read the indices (e.g. as an index-list group selector).
    experimental::tensor_prefetcher_signal(TOPK_PREFETCHER_SIGNAL_ADDR);
    noc.async_atomic_barrier();
#endif
}
