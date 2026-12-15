// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

// Streams tile-rows ("bands") of every input into the `in` DFB, band-major then input-major:
// for each band, input 0's tiles, then input 1's, etc. The compute kernel untilizes them
// in the same order.
void kernel_main() {
    // The inputs come positionally through the `inputs` tensor binding sequence, which carries its
    // own length, so the host passes no tensor count.
    constexpr uint32_t num_tensors = std::tuple_size_v<decltype(tensor::inputs)>;

    const uint32_t num_bands = get_arg(args::num_bands);
    const uint32_t band_start = get_arg(args::band_start);

    auto tensor_accessors_tuple = make_tensor_accessors(tensor::inputs);
    auto accessors = make_abstract_tensor_accessor_wrappers(tensor_accessors_tuple);

    uint32_t wt[num_tensors];
    const auto in_wt = get_arg(args::in_wt);
    for (uint32_t i = 0; i < num_tensors; ++i) {
        wt[i] = in_wt[i];
    }

    DataflowBuffer dfb_in(dfb::in);
    const uint32_t tile_bytes = dfb_in.get_tile_size();
    Noc noc;

    for (uint32_t b = 0; b < num_bands; ++b) {
        const uint32_t band = band_start + b;
        for (uint32_t i = 0; i < num_tensors; ++i) {
            const uint32_t band_first_tile = band * wt[i];
            dfb_in.reserve_back(wt[i]);
            uint32_t l1_write_addr = dfb_in.get_write_ptr();
            for (uint32_t t = 0; t < wt[i]; ++t) {
                noc.async_read(
                    accessors[i],
                    CoreLocalMem<uint8_t>(l1_write_addr),
                    tile_bytes,
                    {.page_id = band_first_tile + t},
                    {});
                l1_write_addr += tile_bytes;
            }
            noc.async_read_barrier();
            dfb_in.push_back(wt[i]);
        }
    }
}
