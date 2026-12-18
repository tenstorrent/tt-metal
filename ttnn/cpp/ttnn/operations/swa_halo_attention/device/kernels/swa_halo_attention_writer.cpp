// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention worker writer (BRISC): each item's 4 bf16 tiles go to out[qt, 4h .. 4h+3] (heads
// concatenated along the width). One barrier per item; cb_out is double-buffered so the next item computes
// while this one drains. Before its first output it reads the first query tile's q block into the front of cb_q on
// this RISC's NoC, so the first window's q does not queue behind K on the reader's NoC (Perf 2); the reader reserves
// cb_q, waits the local QW semaphore and pushes it.

#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "ttnn/cpp/ttnn/operations/swa_halo_attention/device/kernels/swa_halo_attention_args.hpp"

void kernel_main() {
    DeviceZoneScopedN("SWA-WRITER");
    using namespace swa_halo_attention;
    constexpr uint32_t cb_out = get_compile_time_arg_val(writer_ct::CB_OUT);
    constexpr uint32_t heads_per_core = get_compile_time_arg_val(writer_ct::HEADS_PER_CORE);
    constexpr uint32_t v_t = get_compile_time_arg_val(writer_ct::V_T);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(writer_ct::OUT_ROW_TILES);
    constexpr uint32_t hb = get_compile_time_arg_val(writer_ct::HB);  // heads per compute block
    constexpr uint32_t cb_q = get_compile_time_arg_val(writer_ct::CB_Q);
    constexpr uint32_t d_t = get_compile_time_arg_val(writer_ct::D_T);
    constexpr uint32_t q_rows_t = get_compile_time_arg_val(writer_ct::Q_ROWS_T);
    constexpr uint32_t sem_defer_id = get_compile_time_arg_val(writer_ct::SEM_DEFER);
    constexpr uint32_t sem_qw_id = get_compile_time_arg_val(writer_ct::SEM_QW);
    constexpr auto out_args = TensorAccessorArgs<writer_ct::COUNT>();
    constexpr auto q_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = get_tile_size(cb_out);

    const uint32_t out_addr = get_common_arg_val<uint32_t>(writer_common::OUT_ADDR);
    const uint32_t qt0 = get_arg_val<uint32_t>(writer_rt::QT0);
    const uint32_t band = get_arg_val<uint32_t>(writer_rt::BAND);
    const uint32_t head0 = get_arg_val<uint32_t>(writer_rt::HEAD0);
    const auto out_acc = TensorAccessor(out_args, out_addr, tile_bytes);
    const auto q_acc = TensorAccessor(q_args, get_common_arg_val<uint32_t>(writer_common::Q_ADDR), tile_bytes);
    // shorter band: the reader's first-window deferral count
    const uint32_t defer_wait = get_arg_val<uint32_t>(writer_rt::DEFER_WAIT);

    {
        MaybeDeviceZoneScope("W-Q0");
        if (defer_wait) {
            noc_semaphore_wait_min(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_defer_id)), defer_wait);
        }
        const uint32_t l1 = get_write_ptr(cb_q);  // fresh CB: the reader's first reserve returns the same front
#if !defined(SWA_ABL_READ)
        for (uint32_t hh = 0; hh < hb; ++hh) {
            const uint32_t page0 = ((head0 + hh) * q_rows_t + qt0) * d_t;
            for (uint32_t c = 0; c < d_t; ++c) {
                noc_async_read_page(page0 + c, q_acc, l1 + (hh * d_t + c) * tile_bytes);
            }
        }
#endif
        noc_async_read_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_qw_id)) = 1;
    }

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
