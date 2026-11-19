// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), stream norm, reader. Each worker owns tpc consecutive residual tiles of
// one stream: it reads them and their (1 + w) / streams norm-scale tiles (fp32, row 0) and makes the SUM reduce scaler.
// The stream's reducer (its first worker) then waits until all cps partial sums of squares landed in cb_gather; every
// worker waits for its stream's 1 / rms tile in cb_rin (written by the reducer's writer).
//
// It also reads its tpc rows of W_di (ndi tiles each, contiguous pages) for the di partial, overlapped with the norm.
//
// Named compile-time args: tpc, cps, ndi, cb_x, cb_w, cb_scaler, cb_gather, cb_rin, cb_wdi, sem_gather, sem_r.
// Compile-time args: TensorAccessorArgs of residual, norm scale, W_di, chained from 0.
// Runtime args: 0 residual addr, 1 norm-scale addr, 2 first tile, 3 is reducer, 4 W_di addr.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "tools/profiler/kernel_profiler.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"

void kernel_main() {
    const uint32_t h_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_addr = get_arg_val<uint32_t>(1);
    const uint32_t first = get_arg_val<uint32_t>(2);
    const bool is_reducer = get_arg_val<uint32_t>(3) != 0;
    const uint32_t wdi_addr = get_arg_val<uint32_t>(4);

    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t cps = get_named_compile_time_arg_val("cps");
    constexpr uint32_t cb_x = get_named_compile_time_arg_val("cb_x");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_scaler = get_named_compile_time_arg_val("cb_scaler");
    constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
    constexpr uint32_t cb_rin = get_named_compile_time_arg_val("cb_rin");
    constexpr uint32_t sem_gather = get_named_compile_time_arg_val("sem_gather");
    constexpr uint32_t sem_r = get_named_compile_time_arg_val("sem_r");
    constexpr uint32_t ndi = get_named_compile_time_arg_val("ndi");
    constexpr uint32_t cb_wdi = get_named_compile_time_arg_val("cb_wdi");
    constexpr auto h_args = TensorAccessorArgs<0>();
    constexpr auto w_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    const auto h = TensorAccessor(h_args, h_addr);
    const auto w = TensorAccessor(w_args, w_addr);
    constexpr auto wdi_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto wdi = TensorAccessor(wdi_args, wdi_addr);

    dataflow_kernel_lib::prepare_reduce_scaler<cb_scaler, ckernel::PoolType::SUM, ckernel::ReduceDim::REDUCE_ROW>(1.0f);

    const uint32_t x_bytes = get_tile_size(cb_x);
    const uint32_t w_bytes = get_tile_size(cb_w);
    cb_reserve_back(cb_x, tpc);
    cb_reserve_back(cb_w, tpc);
    const uint32_t x_l1 = get_write_ptr(cb_x);
    const uint32_t w_l1 = get_write_ptr(cb_w);
    for (uint32_t i = 0; i < tpc; ++i) {
        noc_async_read_page(first + i, h, x_l1 + i * x_bytes);
        noc_async_read_page(first + i, w, w_l1 + i * w_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_x, tpc);
    cb_push_back(cb_w, tpc);

    // W_di rows first..first+tpc-1: pages first*ndi .. (first+tpc)*ndi - 1 (row-major tiles). Issued now, waited for
    // after the norm's hand-offs below, so the stream norm runs while W_di streams in.
    const uint32_t wdi_bytes = get_tile_size(cb_wdi);
    cb_reserve_back(cb_wdi, tpc * ndi);
    const uint32_t wdi_l1 = get_write_ptr(cb_wdi);
    for (uint32_t t = 0; t < tpc * ndi; ++t) {
        noc_async_read_page(first * ndi + t, wdi, wdi_l1 + t * wdi_bytes);
    }

    if (is_reducer) {  // the stream's partials are written straight into cb_gather by its workers' writers
        volatile tt_l1_ptr uint32_t* gathered =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_gather));
        noc_semaphore_wait(gathered, cps);
        noc_semaphore_set(gathered, 0);
        cb_reserve_back(cb_gather, cps);
        cb_push_back(cb_gather, cps);
    }
    volatile tt_l1_ptr uint32_t* r_landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_r));
    noc_semaphore_wait(r_landed, 1);
    noc_semaphore_set(r_landed, 0);
    cb_reserve_back(cb_rin, 1);
    cb_push_back(cb_rin, 1);

    {
        DeviceZoneScopedN("A-read-wdi");
        noc_async_read_barrier();
    }
    cb_push_back(cb_wdi, tpc * ndi);
}
