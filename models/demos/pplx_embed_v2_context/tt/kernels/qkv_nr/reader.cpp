// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// qkv projection + qk_norm_rope fused, reader / weight multicast (RISCV_0, NOC_0).
// Weight streaming as in the row-owning matmul (tt/kernels/mm_row/reader.cpp):
// every core owns `nrows` whole tile rows of x ([M, K], all K resident in L1); w [K, N] is streamed as full-K column
// panels (Kt x pw tiles) that the sender core reads once and multicasts to all cores.
// Added: the reduce scaler tile, the q/k norm gammas (Dt fp32 tiles each) and the owned rows' cos / signed sin tiles
// (resident, Dt per row) for the norm + RoPE epilogue.
// CTAs: Kt, Nt, pw, n_panels, num_cores, Dt, TensorAccessorArgs x, w, cos, sin, gq, gk, GROW0
// RTAs: x, w, cos, sin, gq, gk addrs, row0, nrows, is_sender, sender_x, sender_y, mc_x0, mc_y0, mc_x1, mc_y1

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
    const uint32_t gq_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gk_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t is_sender = get_arg_val<uint32_t>(a++);
    const uint32_t sender_x = get_arg_val<uint32_t>(a++);
    const uint32_t sender_y = get_arg_val<uint32_t>(a++);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(a++);

    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t Nt = get_compile_time_arg_val(1);
    constexpr uint32_t pw = get_compile_time_arg_val(2);
    constexpr uint32_t n_panels = get_compile_time_arg_val(3);
    constexpr uint32_t num_cores = get_compile_time_arg_val(4);
    constexpr uint32_t Dt = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr auto gq_args = TensorAccessorArgs<s_args.next_compile_time_args_offset()>();
    constexpr auto gk_args = TensorAccessorArgs<gq_args.next_compile_time_args_offset()>();
    // fp32 gammas [32, D] with equal rows -> read row 0 of faces 0 / 1 and replicate locally (no 2 x Dt full
    // tiles per core from DRAM; bit-identical)
    constexpr bool GROW0 = get_compile_time_arg_val(gk_args.next_compile_time_args_offset()) != 0;
    constexpr uint32_t PT = Kt * pw;

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_w(tt::CBIndex::c_1);
    CircularBuffer cb_cos(tt::CBIndex::c_2);
    CircularBuffer cb_sin(tt::CBIndex::c_3);
    CircularBuffer cb_scaler(tt::CBIndex::c_4);
    CircularBuffer cb_gq(tt::CBIndex::c_5);
    CircularBuffer cb_gk(tt::CBIndex::c_6);
    const uint32_t xb = get_tile_size(tt::CBIndex::c_0);
    const uint32_t wb = get_tile_size(tt::CBIndex::c_1);
    const uint32_t cbytes = get_tile_size(tt::CBIndex::c_2);
    const uint32_t gbytes = get_tile_size(tt::CBIndex::c_5);
    const auto xa = TensorAccessor(x_args, x_addr);
    const auto wa = TensorAccessor(w_args, w_addr);
    const auto ca = TensorAccessor(c_args, c_addr);
    const auto sa = TensorAccessor(s_args, s_addr);
    const auto gqa = TensorAccessor(gq_args, gq_addr);
    const auto gka = TensorAccessor(gk_args, gk_addr);
    const uint32_t ready_addr = get_semaphore(0);
    const uint32_t valid_addr = get_semaphore(1);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
    volatile tt_l1_ptr uint32_t* valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(valid_addr);
    const uint64_t sender_ready = get_noc_addr(sender_x, sender_y, ready_addr);

    // reduce scaler (1.0 in the first row of every face, bf16), as tt/kernels/qk_norm_rope/reader.cpp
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

    // x rows first, pushed one row at a time (the first panel's matmul starts on row 0 while the rest land);
    // gammas and cos/sin (needed only by the first epilogue, after two panels) are read after panel 0
    for (uint32_t r = 0; r < nrows; ++r) {
        cb_x.reserve_back(Kt);
        for (uint32_t k = 0; k < Kt; ++k) {
            noc.async_read(xa, cb_x, xb, {.page_id = (row0 + r) * Kt + k}, {.offset_bytes = k * xb});
        }
        noc.async_read_barrier();
        cb_x.push_back(Kt);
    }
    for (uint32_t p = 0; p < n_panels; ++p) {
        cb_w.reserve_back(PT);
        const uint32_t wp = cb_w.get_write_ptr();
        if (is_sender) {
            for (uint32_t k = 0; k < Kt; ++k) {
                for (uint32_t c = 0; c < pw; ++c) {
                    noc.async_read(wa, cb_w, wb, {.page_id = k * Nt + p * pw + c}, {.offset_bytes = (k * pw + c) * wb});
                }
            }
            noc.async_read_barrier();
            if constexpr (num_cores > 1) {
                noc_semaphore_wait(ready, num_cores - 1);
                noc_semaphore_set(ready, 0);
                noc_async_write_multicast(
                    wp, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, wp), PT * wb, num_cores - 1);
                *valid = 1;
                noc_semaphore_set_multicast(
                    valid_addr, get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, valid_addr), num_cores - 1);
                noc_async_writes_flushed();
            }
        } else {
            noc_semaphore_set(valid, 0);
            noc_semaphore_inc(sender_ready, 1);
            noc_semaphore_wait(valid, 1);
        }
        cb_w.push_back(PT);
        if (p == 0) {
            cb_gq.reserve_back(Dt);
            cb_gk.reserve_back(Dt);
            if constexpr (GROW0) {
                constexpr uint32_t ROW = 64, FACE = 1024;  // fp32 face row / face
                const uint32_t bq = cb_gq.get_write_ptr(), bk = cb_gk.get_write_ptr();
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc_async_read(gqa.get_noc_addr(j, 0), bq + j * gbytes, ROW);
                    noc_async_read(gqa.get_noc_addr(j, FACE), bq + j * gbytes + FACE, ROW);
                    noc_async_read(gka.get_noc_addr(j, 0), bk + j * gbytes, ROW);
                    noc_async_read(gka.get_noc_addr(j, FACE), bk + j * gbytes + FACE, ROW);
                }
                noc_async_read_barrier();
                for (uint32_t r = 1; r < 16; r <<= 1) {
                    for (uint32_t j = 0; j < 2 * Dt; ++j) {
                        const uint32_t t = (j < Dt ? bq : bk) + (j % Dt) * gbytes;
                        noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                        noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
                    }
                    noc_async_read_barrier();
                }
                for (uint32_t j = 0; j < 2 * Dt; ++j) {
                    const uint32_t t = (j < Dt ? bq : bk) + (j % Dt) * gbytes;
                    noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
                }
                // (the barrier below also covers these)
            } else {
                for (uint32_t j = 0; j < Dt; ++j) {
                    noc.async_read(gqa, cb_gq, gbytes, {.page_id = j}, {.offset_bytes = j * gbytes});
                    noc.async_read(gka, cb_gk, gbytes, {.page_id = j}, {.offset_bytes = j * gbytes});
                }
            }
            if (nrows > 0) {
                cb_cos.reserve_back(nrows * Dt);
                cb_sin.reserve_back(nrows * Dt);
                for (uint32_t r = 0; r < nrows; ++r) {
                    for (uint32_t j = 0; j < Dt; ++j) {
                        const uint32_t off = (r * Dt + j) * cbytes;
                        noc.async_read(ca, cb_cos, cbytes, {.page_id = (row0 + r) * Dt + j}, {.offset_bytes = off});
                        noc.async_read(sa, cb_sin, cbytes, {.page_id = (row0 + r) * Dt + j}, {.offset_bytes = off});
                    }
                }
            }
            noc.async_read_barrier();
            cb_gq.push_back(Dt);
            cb_gk.push_back(Dt);
            if (nrows > 0) {
                cb_cos.push_back(nrows * Dt);
                cb_sin.push_back(nrows * Dt);
            }
        }
    }
    noc_async_write_barrier();
}
