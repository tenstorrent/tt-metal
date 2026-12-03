// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv_nr 2D, reader (NOC_0). Grid column cx owns head cx (q 0..NQ-1, k, v), grid row cy owns a block of
// tile rows. (1) the head's whole weight column (Kt x Dt tiles) is read once by the column's sender (cx, 0) and
// multicast down the column (cores (cx, 1..gy-1)); it stays resident. (2) Per owned row the row's sender (0, cy) reads
// the x row (Kt tiles) and its cos / signed sin (Dt tiles each) and multicasts them along the grid row (cores
// (1..NH-1, cy)). Both handshakes are the classic one-round ready / valid pair (receivers: valid = 0, ready += 1,
// wait valid; sender: wait ready == n, ready = 0, data, valid multicast); every core of a grid row runs the same
// reserve / push sequence, so the CB slots have the same address on all of them.
// Semaphores: 0 x ready (on the row sender), 1 x valid, 2 w ready (on the column sender), 3 w valid.
// CTAs: Kt, Nt, Dt, NXR (x receivers), NWR (w receivers), TensorAccessorArgs x, w, cos, sin, gamma
// RTAs: x, w, cos, sin, gamma addrs, row0, nrows, head, epi (q/k head), is_xs, xs_x, xs_y, xmc x0 y0 x1 y1,
//       is_ws, ws_x, ws_y, wmc x0 y0 x1 y1

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t c_addr = get_arg_val<uint32_t>(a++);
    const uint32_t s_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t head = get_arg_val<uint32_t>(a++);
    const uint32_t epi = get_arg_val<uint32_t>(a++);
    const uint32_t is_xs = get_arg_val<uint32_t>(a++);
    const uint32_t xs_x = get_arg_val<uint32_t>(a++);
    const uint32_t xs_y = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t xmc_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t is_ws = get_arg_val<uint32_t>(a++);
    const uint32_t ws_x = get_arg_val<uint32_t>(a++);
    const uint32_t ws_y = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t wmc_y1 = get_arg_val<uint32_t>(a++);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t Dt = get_compile_time_arg_val(2);
    constexpr uint32_t NXR = get_compile_time_arg_val(3);
    constexpr uint32_t NWR = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr uint32_t WT = Kt * Dt;

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    CircularBuffer cb_cos(tt::CBIndex::c_2);
    CircularBuffer cb_sin(tt::CBIndex::c_3);
    CircularBuffer cb_scaler(tt::CBIndex::c_4);
    CircularBuffer cb_g(tt::CBIndex::c_5);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t cbytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t gbytes = get_tile_size(tt::CBIndex::c_5);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto ca = TensorAccessor(c_args, c_addr);
    const auto sa = TensorAccessor(s_args, s_addr);
    const auto ga = TensorAccessor(g_args, g_addr);
    const uint32_t xready_addr = get_semaphore(0);
    const uint32_t xvalid_addr = get_semaphore(1);
    const uint32_t wready_addr = get_semaphore(2);
    const uint32_t wvalid_addr = get_semaphore(3);
    volatile tt_l1_ptr uint32_t* xready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xready_addr);
    volatile tt_l1_ptr uint32_t* xvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(xvalid_addr);
    volatile tt_l1_ptr uint32_t* wready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wready_addr);
    volatile tt_l1_ptr uint32_t* wvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wvalid_addr);

    // reduce scaler (bf16 1.0 in row 0 of every face), as tt/kernels/qkv_nr/reader.cpp
    cb_scaler.reserve_back(1);
    volatile tt_l1_ptr uint32_t* scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = 0;
    }
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            scaler[face * 128 + i] = 0x3F803F80;
        }
    }
    cb_scaler.push_back(1);

    if (epi) {
        cb_g.reserve_back(Dt);
        for (uint32_t j = 0; j < Dt; ++j) {
            noc.async_read(ga, cb_g, gbytes, {.page_id = j}, {.offset_bytes = j * gbytes});
        }
    }

    // (1) the head's weight column, resident
    cb_w.reserve_back(WT);
    const uint32_t wp = cb_w.get_write_ptr();
    if (is_ws) {
        for (uint32_t k = 0; k < Kt; ++k) {
            for (uint32_t c = 0; c < Dt; ++c) {
                noc_async_read(wa.get_noc_addr(k * Nt + head * Dt + c), wp + (k * Dt + c) * wb, wb);
            }
        }
        noc_async_read_barrier();
        if constexpr (NWR > 0) {
            noc_semaphore_wait(wready, NWR);
            noc_semaphore_set(wready, 0);
            noc_async_write_multicast(wp, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wp), WT * wb, NWR);
            *wvalid = 1;
            noc_semaphore_set_multicast(
                wvalid_addr, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, wvalid_addr), NWR);
            noc_async_writes_flushed();
        }
    } else {
        noc_semaphore_set(wvalid, 0);
        noc_semaphore_inc(get_noc_addr(ws_x, ws_y, wready_addr), 1);
        noc_semaphore_wait(wvalid, 1);
    }
    cb_w.push_back(WT);
    if (epi) {
        noc_async_read_barrier();
        cb_g.push_back(Dt);
    }

    // (2) x rows + cos / sin rows along the grid row
    const uint64_t xs_ready = get_noc_addr(xs_x, xs_y, xready_addr);
    for (uint32_t r = 0; r < nrows; ++r) {
        cb_x.reserve_back(Kt);
        cb_cos.reserve_back(Dt);
        cb_sin.reserve_back(Dt);
        const uint32_t xp = cb_x.get_write_ptr();
        const uint32_t cp = cb_cos.get_write_ptr();
        const uint32_t sp = cb_sin.get_write_ptr();
        if (is_xs) {
            const uint32_t row = row0 + r;
            for (uint32_t k = 0; k < Kt; ++k) {
                noc.async_read(xa, cb_x, xb, {.page_id = row * Kt + k}, {.offset_bytes = k * xb});
            }
            for (uint32_t j = 0; j < Dt; ++j) {
                noc.async_read(ca, cb_cos, cbytes, {.page_id = row * Dt + j}, {.offset_bytes = j * cbytes});
                noc.async_read(sa, cb_sin, cbytes, {.page_id = row * Dt + j}, {.offset_bytes = j * cbytes});
            }
            noc.async_read_barrier();
            if constexpr (NXR > 0) {
                noc_semaphore_wait(xready, NXR);
                noc_semaphore_set(xready, 0);
                noc_async_write_multicast(xp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xp), Kt * xb, NXR);
                noc_async_write_multicast(cp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, cp), Dt * cbytes, NXR);
                noc_async_write_multicast(sp, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, sp), Dt * cbytes, NXR);
                *xvalid = 1;
                noc_semaphore_set_multicast(
                    xvalid_addr, get_noc_multicast_addr(xmc_x0, xmc_y0, xmc_x1, xmc_y1, xvalid_addr), NXR);
                noc_async_writes_flushed();  // the slot has left before the compute may pop it
            }
        } else {
            noc_semaphore_set(xvalid, 0);
            noc_semaphore_inc(xs_ready, 1);
            noc_semaphore_wait(xvalid, 1);
        }
        cb_x.push_back(Kt);
        cb_cos.push_back(Dt);
        cb_sin.push_back(Dt);
    }
    // self-cleaning: every semaphore of this launch ends at 0
    noc_semaphore_set(xvalid, 0);
    noc_semaphore_set(wvalid, 0);
    noc_async_write_barrier();
}
