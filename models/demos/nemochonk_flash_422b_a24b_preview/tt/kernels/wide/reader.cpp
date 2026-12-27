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
#ifdef WRITER
    const auto update = TensorAccessor(tensor::update);
    constexpr uint32_t inputs = 4;
#else
    constexpr uint32_t inputs = 3;
#endif
    for (uint32_t i = start; i < start + count; ++i) {
        const uint32_t base = (i / LOCAL_TILES) * (3 * LOCAL_TILES) + i % LOCAL_TILES;
        src.reserve_back(inputs);
        for (uint32_t s = 0; s < 3; ++s) {
            noc.async_read(streams, src, bytes, {.page_id = base + s * LOCAL_TILES}, {.offset_bytes = s * bytes});
        }
#ifdef WRITER
        noc.async_read(update, src, bytes, {.page_id = i}, {.offset_bytes = 3 * bytes});
#endif
        noc.async_read_barrier();
        src.push_back(inputs);
    }
}
