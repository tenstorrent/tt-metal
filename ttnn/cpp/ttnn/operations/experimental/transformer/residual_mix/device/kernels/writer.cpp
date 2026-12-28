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
    constexpr uint32_t planes = 3;
#else
    constexpr uint32_t planes = 1;
#endif
#if defined(SHORTCUT) || defined(READ_UPDATED)
    const auto shortcut = TensorAccessor(tensor::shortcut);
#endif
    for (uint32_t i = start; i < start + count * TILE_STRIDE; i += TILE_STRIDE) {
        dst.wait_front(MIX_OUTPUT_TILES);
        for (uint32_t s = 0; s < planes; ++s) {
            noc.async_write(dst, out, bytes, {.offset_bytes = s * bytes}, {.page_id = i + s * PLANE_TILES});
        }
#if defined(SHORTCUT) || defined(READ_UPDATED)
        noc.async_write(dst, shortcut, bytes, {.offset_bytes = planes * bytes}, {.page_id = i});
#endif
        noc.async_write_barrier();
        dst.pop_front(MIX_OUTPUT_TILES);
    }
}
