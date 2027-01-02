// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t start = get_arg(args::start);
    const uint32_t count = get_arg(args::count);
    const auto streams = TensorAccessor(tensor::streams);
    DataflowBuffer src(dfb::src);
    const uint32_t bytes = src.get_tile_size();
    Noc noc;
    constexpr auto stride = get_arg(args::tile_stride);
    constexpr auto plane_tiles = get_arg(args::plane_tiles);
    constexpr bool write_update = get_arg(args::write_update);
    constexpr uint32_t inputs = 3 + write_update;
    for (uint32_t i = start; i < start + count * stride; i += stride) {
        src.reserve_back(inputs);
        for (uint32_t s = 0; s < 3; ++s) {
            noc.async_read(streams, src, bytes, {.page_id = i + s * plane_tiles}, {.offset_bytes = s * bytes});
        }
        if constexpr (write_update) {
            const auto update = TensorAccessor(tensor::update);
            noc.async_read(update, src, bytes, {.page_id = i}, {.offset_bytes = 3 * bytes});
        }
        noc.async_read_barrier();
        src.push_back(inputs);
    }
}
