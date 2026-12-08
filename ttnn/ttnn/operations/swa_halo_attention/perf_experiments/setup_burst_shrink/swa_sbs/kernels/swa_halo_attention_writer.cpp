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
    [[maybe_unused]] constexpr uint32_t cb_q = get_compile_time_arg_val(5);
    [[maybe_unused]] constexpr uint32_t d_t = get_compile_time_arg_val(6);
    [[maybe_unused]] constexpr uint32_t q_rows_t = get_compile_time_arg_val(7);
    [[maybe_unused]] constexpr uint32_t sem_qready_id = get_compile_time_arg_val(8);
    constexpr auto out_args = TensorAccessorArgs<9>();
    [[maybe_unused]] constexpr auto q_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t qt0 = get_arg_val<uint32_t>(1);
    const uint32_t band = get_arg_val<uint32_t>(2);
    const uint32_t head0 = get_arg_val<uint32_t>(3);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);

#if defined(SBS_QNOC1)
    // setup_burst_shrink (qnoc1): the first query tile's q block 0 is read here on this RISC's NoC (NoC 1) while the
    // reader reads the first window's K rows on NoC 0: the startup burst uses both NoCs. cb_q is fresh, so its write
    // pointer is the base on both RISCs; the reader reserves / pushes it and waits QREADY before the push.
    // qnoc1l: only the band leaders' q goes to NoC 1 (the followers keep theirs on NoC 0), halving the NoC 1 load
    // that the fabric / ring cores (BRISC, NoC 1) share at startup
#if defined(SBS_QNOC1L)
    if (get_arg_val<uint32_t>(5) != 0)
#endif
    {
        MaybeDeviceZoneScope("W-Q0");
        const auto q_acc = TensorAccessor(q_args, get_arg_val<uint32_t>(4), tile_bytes);
        const uint32_t l1 = get_write_ptr(cb_q);
        for (uint32_t hh = 0; hh < hb; ++hh) {
            const uint32_t page0 = ((head0 + hh) * q_rows_t + qt0) * d_t;
            for (uint32_t c = 0; c < d_t; ++c) {
                noc_async_read_page(page0 + c, q_acc, l1 + (hh * d_t + c) * tile_bytes);
            }
        }
        noc_async_read_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_qready_id)) = 1;
    }
#endif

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
