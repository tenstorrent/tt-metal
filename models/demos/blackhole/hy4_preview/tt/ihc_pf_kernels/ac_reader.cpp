// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// B54 (hy4opt2) iHC prefill ALL-CORE merged PRE, reader. Core (g, cg): token tile-rows [g*NR, g*NR+NR) x column tiles
// [cg*CW, cg*CW+CW) of the 4 streams, all of it resident in L1 (cb_xm / cb_xc alias the same memory: matmul-mode and
// exact-fp32-mode views). Cores cg < NR own row cg of the group: they reduce the CG partials (M, Q) of their row, build
// pp, and later reduce the CG partials of sum h^2 (the compute / writer kernels do that; this kernel only waits for the
// remote writes and hands the pages to compute).
// CT: 0 xm, 1 xc, 2 w, 3 cst, 4 cst2, 5 ex, 6 ppin, 7 s, 8 rsin, 9 wn, 10 TR, 11 NTD, 12 NR, 13 CW, 14 CG, 15 SEM_ARR,
// 16 SEM_PP, 17 SEM_RS, accessors x, w, cst, wn. Common: addresses x, w, cst, wn. RT: g, cg.
#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_xm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_xc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_cst = get_compile_time_arg_val(3);
    constexpr uint32_t cb_cst2 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ex = get_compile_time_arg_val(5);
    constexpr uint32_t cb_ppin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_s = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rsin = get_compile_time_arg_val(8);
    constexpr uint32_t cb_wn = get_compile_time_arg_val(9);
    constexpr uint32_t TR = get_compile_time_arg_val(10);
    constexpr uint32_t NTD = get_compile_time_arg_val(11);
    constexpr uint32_t NR = get_compile_time_arg_val(12);
    constexpr uint32_t CW = get_compile_time_arg_val(13);
    constexpr uint32_t CG = get_compile_time_arg_val(14);
    constexpr uint32_t SEM_ARR = get_compile_time_arg_val(15);
    constexpr uint32_t SEM_PP = get_compile_time_arg_val(16);
    constexpr uint32_t SEM_RS = get_compile_time_arg_val(17);
    constexpr uint32_t RB = get_compile_time_arg_val(18);  // rows of x per read batch / barrier
    constexpr uint32_t SB = get_compile_time_arg_val(19);  // x tiles per read barrier (4 * CW = a whole row)
    constexpr auto x_args = TensorAccessorArgs<20>();
    constexpr auto w_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    constexpr auto n_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;
    const uint32_t g = get_arg_val<uint32_t>(0);
    const uint32_t cg = get_arg_val<uint32_t>(1);
    const bool own = cg < NR;
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), TILE);
    const auto w_acc = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), TILE);
    const auto c_acc = TensorAccessor(c_args, get_common_arg_val<uint32_t>(2), TILE);
    const auto n_acc = TensorAccessor(n_args, get_common_arg_val<uint32_t>(3), 2048);
    Noc noc;
    experimental::CB cbx(cb_xm), cbxc(cb_xc), cbw(cb_w), cbc(cb_cst), cbc2(cb_cst2), cbe(cb_ex), cbp(cb_ppin),
        cbs(cb_s), cbr(cb_rsin), cbn(cb_wn);
    // claim the remote-written buffers first (their L1 addresses are the CB bases on every core)
    cbe.reserve_back(2 * CG);
    cbp.reserve_back(NR);
    cbr.reserve_back(NR);
    cbs.reserve_back(4 * NR);
    // constants, norm weights, w (resident)
    cbc.reserve_back(1);
    cbc2.reserve_back(4);
    cbn.reserve_back(CW);
    cbw.reserve_back(4 * CW);
    noc.async_read(c_acc, cbc, TILE, {.page_id = 0, .offset_bytes = 0}, {.offset_bytes = 0});
    for (uint32_t t = 1; t < 5; ++t) {
        noc.async_read(c_acc, cbc2, TILE, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = (t - 1) * TILE});
    }
    for (uint32_t s = 0; s < 4; ++s) {
        for (uint32_t j = 0; j < CW; ++j) {
            noc.async_read(
                w_acc,
                cbw,
                TILE,
                {.page_id = s * NTD + cg * CW + j, .offset_bytes = 0},
                {.offset_bytes = (s * CW + j) * TILE});
        }
    }
    for (uint32_t j = 0; j < CW; ++j) {
        noc.async_read(n_acc, cbn, 2048, {.page_id = cg * CW + j, .offset_bytes = 0}, {.offset_bytes = j * 2048});
    }
    noc.async_read_barrier();
    cbc.push_back(1);
    cbc2.push_back(4);
    cbn.push_back(CW);
    cbw.push_back(4 * CW);
    {
        DeviceZoneScopedN("rW");
    }
    // x rows (resident): page (i * 4 + s) * CW + j
    for (uint32_t i0 = 0; i0 < NR; i0 += RB) {
        cbx.reserve_back(RB * 4 * CW);
        for (uint32_t ii = 0; ii < RB; ++ii) {
            const uint32_t r = g * NR + i0 + ii;
            for (uint32_t s = 0; s < 4; ++s) {
                for (uint32_t j = 0; j < CW; ++j) {
                    noc.async_read(
                        x_acc,
                        cbx,
                        TILE,
                        {.page_id = s * TR * NTD + r * NTD + cg * CW + j, .offset_bytes = 0},
                        {.offset_bytes = ((ii * 4 + s) * CW + j) * TILE});
                    if (((s * CW + j + 1) % SB) == 0) {
                        noc.async_read_barrier();  // at most SB x tiles in flight per core
                    }
                }
            }
        }
        noc.async_read_barrier();
        cbx.push_back(RB * 4 * CW);
        cbxc.push_back(RB * 4 * CW);  // alias view: same pages, same fifo position
        {
            DeviceZoneScopedN("rX");
        }
    }
    // round 1 (owner): CG (M, Q) partials of my row have arrived
    if (own) {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
        noc_semaphore_wait(sem, CG);
        noc_semaphore_set(sem, 0);
        cbe.push_back(2 * CG);
    }
    {
        DeviceZoneScopedN("rE1");
    }
    // pp tiles of the NR rows (broadcast by their owners) -> the 4 pre tiles S_s per row (column s replicated)
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PP));
        noc_semaphore_wait(sem, NR);
        noc_semaphore_set(sem, 0);
    }
    {
        DeviceZoneScopedN("rPP");
    }
    // the owners have written the S tiles straight into cb_s (pages cg * 4 + k)
    cbs.push_back(4 * NR);
    {
        DeviceZoneScopedN("rS");
    }
    // round 2 (owner): CG partial sums of squares of h of my row
    if (own) {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_ARR));
        noc_semaphore_wait(sem, CG);
        noc_semaphore_set(sem, 0);
        cbe.reserve_back(CG);
        cbe.push_back(CG);
    }
    {
        DeviceZoneScopedN("rE2");
    }
    // rs tiles of the NR rows
    {
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_RS));
        noc_semaphore_wait(sem, NR);
        noc_semaphore_set(sem, 0);
    }
    cbr.push_back(NR);
    {
        DeviceZoneScopedN("rRS");
    }
}
