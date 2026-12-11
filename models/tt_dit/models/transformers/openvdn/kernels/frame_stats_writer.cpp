// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for frame_stats_compute.cpp: per unit u, A's 16 fp32 tiles (row-major) then B's 16, into `[F, H, 128, 128]`
// fp32 tiled a and b (unit u = f H + h, pages u 16 ..).
//
// Compile-time args: the tensor accessor args of a, b. Common runtime args: a, b addresses. Runtime args: first unit,
// number of units.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"

namespace {
constexpr uint32_t cb_out = 16;
constexpr uint32_t TILES = 16;
}  // namespace

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(0);
    const uint32_t count = get_arg_val<uint32_t>(1);

    constexpr auto a_args = TensorAccessorArgs<0>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();

    Noc noc;
    DataflowBuffer out(cb_out);
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);
    const uint32_t bytes = out.get_entry_size();

    for (uint32_t u = first; u < first + count; ++u) {
        for (uint32_t t = 0; t < 2 * TILES; ++t) {
            out.wait_front(1);
            if (t < TILES) {
                noc.async_write(out, a, bytes, {}, {.page_id = u * TILES + t});
            } else {
                noc.async_write(out, b, bytes, {}, {.page_id = u * TILES + t - TILES});
            }
            noc.async_writes_flushed();
            out.pop_front(1);
        }
    }
    noc.async_write_barrier();
}
