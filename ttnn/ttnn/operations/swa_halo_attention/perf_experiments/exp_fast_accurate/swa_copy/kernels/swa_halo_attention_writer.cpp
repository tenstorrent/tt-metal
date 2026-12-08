// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker writer (BRISC): each item's 4 bf16 tiles go to out[qt, 4h .. 4h+3] (heads
// concatenated along the width). One barrier per item; cb_out is double-buffered so the next item computes
// while this one drains.

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    DeviceZoneScopedN("SWA-WRITER");
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t heads_per_core = get_compile_time_arg_val(1);
    constexpr uint32_t v_t = get_compile_time_arg_val(2);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t hb = get_compile_time_arg_val(4);  // heads per compute block
    constexpr auto out_args = TensorAccessorArgs<5>();
    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t qt0 = get_arg_val<uint32_t>(1);
    const uint32_t band = get_arg_val<uint32_t>(2);
    const uint32_t head0 = get_arg_val<uint32_t>(3);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

    // the compute packs one head block [hb heads x v_t tiles] at a time, head-major: the block's heads are adjacent in
    // out's width, so a block is hb * v_t consecutive out pages
    for (uint32_t i = 0; i < band; ++i) {
        for (uint32_t h0 = 0; h0 < heads_per_core; h0 += hb) {
            {
                MaybeDeviceZoneScope("W-WAIT");
                cb_wait_front(cb_out, hb * v_t);
            }
            MaybeDeviceZoneScope("W-WRITE");
            const uint32_t l1 = get_read_ptr(cb_out);
            const uint32_t page0 = (qt0 + i) * out_row_tiles + (head0 + h0) * v_t;
#if !defined(SWA_ABL_WRITE)
            for (uint32_t c = 0; c < hb * v_t; ++c) {
                noc_async_write_page(page0 + c, out_acc, l1 + c * tile_bytes);
            }
#endif
            noc_async_write_barrier();
            cb_pop_front(cb_out, hb * v_t);
        }
    }
}
