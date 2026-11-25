// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// B54 (hy4opt2) iHC prefill ALL-CORE merged PRE, writer. Exchange (remote L1 writes + semaphores) and output.
// CT: 0 part (M, Q per row: 2 pages), 1 part2 (sum h^2 tile per row), 2 ppo, 3 rso, 4 out (bf16), 5 ex, 6 ppin, 7 rsin,
// 8 NR, 9 CW, 10 CG, 11 NTD, 12 SEM_ARR, 13 SEM_PP, 14 SEM_RS, accessors hout (2048 B pages), st (4096 B pages).
// Common: addresses hout, st. RT: g, cg, owner xy of rows 0..NR-1 (2 * NR words), xy of the CG cores of the group.
#include <stdint.h>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_part2 = get_compile_time_arg_val(1);
    constexpr uint32_t cb_ppo = get_compile_time_arg_val(2);
    constexpr uint32_t cb_rso = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t cb_ex = get_compile_time_arg_val(5);
    constexpr uint32_t cb_ppin = get_compile_time_arg_val(6);
    constexpr uint32_t cb_rsin = get_compile_time_arg_val(7);
    constexpr uint32_t NR = get_compile_time_arg_val(8);
    constexpr uint32_t CW = get_compile_time_arg_val(9);
    constexpr uint32_t CG = get_compile_time_arg_val(10);
    constexpr uint32_t NTD = get_compile_time_arg_val(11);
    constexpr uint32_t SEM_ARR = get_compile_time_arg_val(12);
    constexpr uint32_t SEM_PP = get_compile_time_arg_val(13);
    constexpr uint32_t SEM_RS = get_compile_time_arg_val(14);
    constexpr uint32_t cb_sbuf = get_compile_time_arg_val(15);
    constexpr uint32_t cb_s = get_compile_time_arg_val(16);
    constexpr uint32_t GX = get_compile_time_arg_val(17);
    constexpr auto h_args = TensorAccessorArgs<18>();
    constexpr auto s_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr uint32_t TILE = 4096;
    const uint32_t g = get_arg_val<uint32_t>(0);
    const uint32_t cg = get_arg_val<uint32_t>(1);
    const bool own = cg < NR;
    const auto h_acc = TensorAccessor(h_args, get_common_arg_val<uint32_t>(0), 2048);
    const auto s_acc = TensorAccessor(s_args, get_common_arg_val<uint32_t>(1), TILE);
    Noc noc;
    // NoC coordinates of logical core idx (common args 2.. : x of the GX columns, then y of the rows): keeps the
    // per-core runtime args tiny (host launch cost)
    auto nx = [&](uint32_t idx) { return get_common_arg_val<uint32_t>(2 + idx % GX); };
    auto ny = [&](uint32_t idx) { return get_common_arg_val<uint32_t>(2 + GX + idx / GX); };
    experimental::CB cbpart(cb_part), cbpart2(cb_part2), cbppo(cb_ppo), cbrso(cb_rso), cbout(cb_out), cbe(cb_ex),
        cbp(cb_ppin), cbr(cb_rsin), cbsb(cb_sbuf), cbs(cb_s);
    const uint32_t ex_base = cbe.get_write_ptr();
    const uint32_t pp_base = cbp.get_write_ptr();
    const uint32_t s_base = cbs.get_write_ptr();
    const uint32_t rs_base = cbr.get_write_ptr();
    const uint32_t sem_arr = get_semaphore(SEM_ARR);
    const uint32_t sem_pp = get_semaphore(SEM_PP);
    const uint32_t sem_rs = get_semaphore(SEM_RS);
    // ---- round 1: (M, Q) partial tiles of row i -> owner of row i, slot cg
    for (uint32_t i = 0; i < NR; ++i) {
        cbpart.wait_front(2);
        const uint32_t ox = nx(g * CG + i), oy = ny(g * CG + i);
        noc_async_write(cbpart.get_read_ptr(), get_noc_addr(ox, oy, ex_base + cg * 2 * TILE), 2 * TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(ox, oy, sem_arr), 1);
        noc_async_atomic_barrier();
        cbpart.pop_front(2);
    }
    {
        DeviceZoneScopedN("wR1");
    }
    // ---- owner: pp tile of my row -> st (page g * NR + cg); the 4 pre tiles S_k of my row (column k of pp replicated
    // over
    //      the columns: exact bit copies, built here) -> slots (cg * 4 + k) of the S buffer of every core of the group
    if (own) {
        cbppo.wait_front(1);
        noc.async_write(cbppo, s_acc, TILE, {.offset_bytes = 0}, {.page_id = g * NR + cg, .offset_bytes = 0});
        {
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbppo.get_read_ptr());
            volatile tt_l1_ptr uint32_t* dstb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cbsb.get_write_ptr());
            for (uint32_t k = 0; k < 4; ++k) {
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t v = src[((t >> 4) << 9) + ((t & 15) << 4) + k];
                    volatile tt_l1_ptr uint32_t* d = dstb + k * 1024 + ((t >> 4) << 9) + ((t & 15) << 4);
                    for (uint32_t c = 0; c < 16; ++c) {
                        d[c] = v;
                        d[256 + c] = v;
                    }
                }
            }
        }
        noc_async_write_barrier();
        const uint32_t sb = cbsb.get_write_ptr();
        for (uint32_t c = 0; c < CG; ++c) {
            const uint32_t tx = nx(g * CG + c), ty = ny(g * CG + c);
            noc_async_write(sb, get_noc_addr(tx, ty, s_base + cg * 4 * TILE), 4 * TILE);
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < CG; ++c) {
            const uint32_t tx = nx(g * CG + c), ty = ny(g * CG + c);
            noc_semaphore_inc(get_noc_addr(tx, ty, sem_pp), 1);
        }
        noc_async_atomic_barrier();
        cbppo.pop_front(1);
    }
    // ---- round 2: sum h^2 tile of row i -> owner of row i, slot cg
    for (uint32_t i = 0; i < NR; ++i) {
        cbpart2.wait_front(1);
        const uint32_t ox = nx(g * CG + i), oy = ny(g * CG + i);
        noc_async_write(cbpart2.get_read_ptr(), get_noc_addr(ox, oy, ex_base + cg * TILE), TILE);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(ox, oy, sem_arr), 1);
        noc_async_atomic_barrier();
        cbpart2.pop_front(1);
    }
    {
        DeviceZoneScopedN("wR2");
    }
    if (own) {
        cbrso.wait_front(1);
        const uint32_t src = cbrso.get_read_ptr();
        for (uint32_t c = 0; c < CG; ++c) {
            const uint32_t tx = nx(g * CG + c), ty = ny(g * CG + c);
            noc_async_write(src, get_noc_addr(tx, ty, rs_base + cg * TILE), TILE);
        }
        noc_async_write_barrier();
        for (uint32_t c = 0; c < CG; ++c) {
            const uint32_t tx = nx(g * CG + c), ty = ny(g * CG + c);
            noc_semaphore_inc(get_noc_addr(tx, ty, sem_rs), 1);
        }
        noc_async_atomic_barrier();
        cbrso.pop_front(1);
    }
    {
        DeviceZoneScopedN("wRS");
    }
    // ---- h (bf16), row by row
    for (uint32_t i = 0; i < NR; ++i) {
        cbout.wait_front(CW);
        const uint32_t r = g * NR + i;
        for (uint32_t j = 0; j < CW; ++j) {
            noc.async_write(
                cbout, h_acc, 2048, {.offset_bytes = j * 2048}, {.page_id = r * NTD + cg * CW + j, .offset_bytes = 0});
        }
        noc.async_write_barrier();
        cbout.pop_front(CW);
    }
    {
        DeviceZoneScopedN("wEnd");
    }
}
