// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E7 reader (RISCV_1): the fused shared-expert RMS norm, one core = (nrow row tiles) x (ncol column tiles) of x.
//   1. g row 0 for the core's ncol column tiles (two 64 B reads a tile: face 0 / face 1 rows 0-1) -> cb_g
//   2. x tiles from DRAM -> cb_x (all resident), batches of XB tiles
//   3. the reduce scaler tile (1/H in row 0 of each face) -> cb_scaler
//   4. per row tile r: wait until the C group peers' partial tiles have landed in cb_gath (semaphore r == C),
//      reset the semaphore, push the C pages to the compute.
#include <cstdint>
#include "api/debug/kernel_profiler.hpp"
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gath = get_compile_time_arg_val(3);
    constexpr uint32_t Ht = get_compile_time_arg_val(4);
    constexpr uint32_t scaler_bf16 = get_compile_time_arg_val(5);
    constexpr uint32_t XB = get_compile_time_arg_val(6);
    constexpr auto x_args = TensorAccessorArgs<7>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_arg_val<uint32_t>(1);
    const uint32_t row0 = get_arg_val<uint32_t>(2);
    const uint32_t nrow = get_arg_val<uint32_t>(3);
    const uint32_t col0 = get_arg_val<uint32_t>(4);
    const uint32_t ncol = get_arg_val<uint32_t>(5);
    const uint32_t C = get_arg_val<uint32_t>(6);

    const auto xs = TensorAccessor(x_args, x_addr);
    const auto gs = TensorAccessor(g_args, g_addr);
    constexpr uint32_t TB = 2048;  // bf16 tile

    {
    DeviceZoneScopedN("E7_RD_X");
    // g: row 0 of each column tile lives in face 0 row 0 (offset 0) and face 1 row 0 (offset 512)
    cb_reserve_back(cb_g, ncol);
    {
        uint32_t l1 = get_write_ptr(cb_g);
        for (uint32_t j = 0; j < ncol; ++j) {
            const uint64_t a = gs.get_noc_addr(col0 + j);
            noc_async_read(a, l1, 64);
            noc_async_read(a + 512, l1 + 512, 64);
            l1 += TB;
        }
    }

    // x tiles
    bool g_pushed = false;
    for (uint32_t r = 0; r < nrow; ++r) {
        const uint32_t p0 = (row0 + r) * Ht + col0;
        for (uint32_t j0 = 0; j0 < ncol; j0 += XB) {
            const uint32_t n = (ncol - j0) < XB ? (ncol - j0) : XB;
            cb_reserve_back(cb_x, n);
            uint32_t l1 = get_write_ptr(cb_x);
            for (uint32_t k = 0; k < n; ++k) {
                noc_async_read_page(p0 + j0 + k, xs, l1);
                l1 += TB;
            }
            noc_async_read_barrier();
            if (!g_pushed) {
                cb_push_back(cb_g, ncol);
                g_pushed = true;
            }
            cb_push_back(cb_x, n);
        }
    }

    }
    // reduce scaler: zeros, then row 0 of each face = 1/H (bf16)
    cb_reserve_back(cb_scaler, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0;
        }
        const uint32_t two = scaler_bf16 | (scaler_bf16 << 16);
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t k = 0; k < 8; ++k) {
                p[f * 128 + k] = two;
            }
        }
    }
    cb_push_back(cb_scaler, 1);

    DeviceZoneScopedN("E7_RD_GATH");
    // gather: the peers multicast their partial tiles straight into cb_gath; semaphore r counts them
    for (uint32_t r = 0; r < nrow; ++r) {
        cb_reserve_back(cb_gath, C);
        volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(r));
        noc_semaphore_wait(sem, C);
        noc_semaphore_set(sem, 0);
        cb_push_back(cb_gath, C);
    }
}
