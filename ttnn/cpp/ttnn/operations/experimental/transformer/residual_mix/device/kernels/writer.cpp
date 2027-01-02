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
    constexpr auto stride = get_arg(args::tile_stride);
    constexpr auto plane_tiles = get_arg(args::plane_tiles);
    constexpr uint32_t planes = get_arg(args::write_update) ? 3 : 1;
    constexpr bool extra_read = get_arg(args::extra_read);
    constexpr uint32_t outputs = planes + extra_read;
    for (uint32_t i = start; i < start + count * stride; i += stride) {
        dst.wait_front(outputs);
        for (uint32_t s = 0; s < planes; ++s) {
            noc.async_write(dst, out, bytes, {.offset_bytes = s * bytes}, {.page_id = i + s * plane_tiles});
        }
        if constexpr (extra_read) {
            const auto shortcut = TensorAccessor(tensor::shortcut);
            noc.async_write(dst, shortcut, bytes, {.offset_bytes = planes * bytes}, {.page_id = i});
        }
        noc.async_write_barrier();
        dst.pop_front(outputs);
    }
}
