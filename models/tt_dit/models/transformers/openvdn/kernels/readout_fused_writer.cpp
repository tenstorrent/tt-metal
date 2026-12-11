// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Writer for readout_fused_compute.cpp: unit u = (f h + head) RT + rt goes to tile row `row_tile0 + f stride_tiles +
// rt` of the `[1, 1, R, h 128]` fp32 rows, column tiles 4 head .. 4 head + 3. Rows no unit covers are left as they
// are. W_BATCH units' tiles are written before one flush frees their buffer slots.
//
// Compile-time args: W_BATCH (units written per flush), then the tensor accessor args of the output.
// Runtime args: output address, first unit, units, heads, RT, row_tile0, stride_tiles.

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "api/debug/kernel_profiler.hpp"

// Profiler zones only when built with VDN_ZONES (OPENVDN_READOUT_PROFILE=1): in-loop zones slow the kernel in the block.
#ifdef VDN_ZONES
#define VDN_ZONE(name) DeviceZoneScopedN(name)
#else
#define VDN_ZONE(name)
#endif

namespace {
constexpr uint32_t cb_out = 16;
constexpr uint32_t HEAD_TILES = 4;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t count = get_arg_val<uint32_t>(2);
    const uint32_t heads = get_arg_val<uint32_t>(3);
    const uint32_t rt_count = get_arg_val<uint32_t>(4);
    const uint32_t row_tile0 = get_arg_val<uint32_t>(5);
    const uint32_t stride_tiles = get_arg_val<uint32_t>(6);
    const uint32_t frames = get_arg_val<uint32_t>(7);

    constexpr uint32_t W_BATCH = get_compile_time_arg_val(0);
    constexpr bool HEAD_MAJOR = get_compile_time_arg_val(1) != 0;  // as the reader
    constexpr auto out_args = TensorAccessorArgs<2>();

    Noc noc;
    DataflowBuffer out_buf(cb_out);
    const uint32_t tile_bytes = out_buf.get_entry_size();
    const auto out = TensorAccessor(out_args, out_addr);
    const uint32_t col_tiles = heads * HEAD_TILES;

    for (uint32_t u = first; u < first + count; ++u) {
        const uint32_t g = u / rt_count;
        const uint32_t f = HEAD_MAJOR ? g % frames : g / heads;
        const uint32_t head = HEAD_MAJOR ? g / frames : g % heads;
        const uint32_t row_tile = row_tile0 + f * stride_tiles + u % rt_count;
        const uint32_t i = (u - first) % W_BATCH;
        {
            VDN_ZONE("WR-WAIT");
            out_buf.wait_front((i + 1) * HEAD_TILES);
        }
        for (uint32_t c = 0; c < HEAD_TILES; ++c) {
            noc.async_write(
                out_buf,
                out,
                tile_bytes,
                {.offset_bytes = (i * HEAD_TILES + c) * tile_bytes},
                {.page_id = row_tile * col_tiles + head * HEAD_TILES + c});
        }
        if (i + 1 == W_BATCH || u + 1 == first + count) {
            VDN_ZONE("WR-FLUSH");
            noc.async_writes_flushed();
            out_buf.pop_front((i + 1) * HEAD_TILES);
        }
    }
    noc.async_write_barrier();
}
