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
    const auto out = TensorAccessor(tensor::out);
    DataflowBuffer dst(dfb::dst);
    const uint32_t bytes = dst.get_tile_size();
    Noc noc;
#ifdef WRITER
    constexpr uint32_t outputs = 3;
#elif defined(SHORTCUT)
    constexpr uint32_t outputs = 2;
    const auto shortcut = TensorAccessor(tensor::shortcut);
#else
    constexpr uint32_t outputs = 1;
#endif
    for (uint32_t i = start; i < start + count; ++i) {
        dst.wait_front(outputs);
#ifdef SHORTCUT
        noc.async_write(dst, out, bytes, {.offset_bytes = 0}, {.page_id = i});
        noc.async_write(dst, shortcut, bytes, {.offset_bytes = bytes}, {.page_id = i});
#else
        const uint32_t base = (i / LOCAL_TILES) * (outputs * LOCAL_TILES) + i % LOCAL_TILES;
        for (uint32_t s = 0; s < outputs; ++s) {
            noc.async_write(dst, out, bytes, {.offset_bytes = s * bytes}, {.page_id = base + s * LOCAL_TILES});
        }
#endif
        noc.async_write_barrier();
        dst.pop_front(outputs);
    }
}
