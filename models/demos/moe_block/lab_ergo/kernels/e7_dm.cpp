// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E7 data movement, both DM RISCs (ROLE 0 = RISCV_0 on NOC 0, ROLE 1 = RISCV_1 on NOC 1), for the fused
// shared-expert RMS norm. Each x / y page goes over the NoC with the shorter path between its DRAM bank and this core:
// on Blackhole banks 0-3 sit on the west edge (x 0) and banks 4-7 in the middle (x 9); NOC 0 runs east / south,
// NOC 1 west / north. A read's data flows bank -> core, a write's core -> bank, so a page read on one NoC is written
// on the other. Each RISC moves only its class of pages, into / out of the resident CBs:
//   ROLE 1: g row 0 (-> cb_g), its x pages per chunk, then posts chunk progress (semaphore SEM_PROG); the reduce
//           scaler; per row tile: waits for the C partials (semaphore r == C) and pushes cb_gath, then writes its y.
//   ROLE 0: its x pages per chunk, waits for ROLE 1's progress, pushes the chunk to cb_x (the only cb_x producer);
//           per row tile multicasts this core's partial into slot (r * C + c) of cb_gath on the group rectangle and
//           increments semaphore r on each group core; then writes its y pages.
// Both consumers of cb_out only wait on cumulative counts (no pops: cb_out is resident).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(2);
    constexpr uint32_t cb_part = get_compile_time_arg_val(3);
    constexpr uint32_t cb_gath = get_compile_time_arg_val(4);
    constexpr uint32_t cb_out = get_compile_time_arg_val(5);
    constexpr uint32_t Ht = get_compile_time_arg_val(6);
    constexpr uint32_t scaler_bf16 = get_compile_time_arg_val(7);
    constexpr uint32_t XB = get_compile_time_arg_val(8);
    constexpr uint32_t WB = get_compile_time_arg_val(9);
    constexpr uint32_t ROLE = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_PROG = get_compile_time_arg_val(11);
    constexpr uint32_t SPLIT = get_compile_time_arg_val(12);  // 0: ROLE 1 moves every page (no split)
    constexpr uint32_t XCH = get_compile_time_arg_val(13);   // 0: 4 KB partial multicast; 1: row c of V + a flag
    constexpr uint32_t cb_ones = get_compile_time_arg_val(14);
    constexpr auto x_args = TensorAccessorArgs<15>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto y_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

    uint32_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t g_addr = get_arg_val<uint32_t>(a++);
    const uint32_t y_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrow = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncol = get_arg_val<uint32_t>(a++);
    const uint32_t c = get_arg_val<uint32_t>(a++);
    const uint32_t C = get_arg_val<uint32_t>(a++);
    const uint32_t left = get_arg_val<uint32_t>(a++);
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t peers = a;

    const auto xs = TensorAccessor(x_args, x_addr);
    const auto gs = TensorAccessor(g_args, g_addr);
    const auto ys = TensorAccessor(y_args, y_addr);
    constexpr uint32_t TB = 2048;
    constexpr uint32_t PB = 4096;

    // bank side table: page p lives in bank p % NUM_DRAM_BANKS (interleaved); west = same NoC x as bank 0
    constexpr uint32_t NB = NUM_DRAM_BANKS;
    uint32_t read_role[NB];
    {
        const uint32_t x_west = (uint32_t)((xs.get_noc_addr(0) >> NOC_ADDR_LOCAL_BITS) & ((1 << NOC_ADDR_NODE_ID_BITS) - 1));
        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t bx = (uint32_t)((xs.get_noc_addr(b) >> NOC_ADDR_LOCAL_BITS) & ((1 << NOC_ADDR_NODE_ID_BITS) - 1));
            const bool west = bx == x_west;
            // read on NOC 0 (eastward) when the bank is west of a left core or east of a right core
            read_role[b] = SPLIT ? ((west == (left != 0)) ? 0 : 1) : 1;
        }
    }
    auto reads_mine = [&](uint32_t p) { return read_role[p % NB] == ROLE; };
    // SPLIT 1: a page is written on the other NoC than it is read on (shorter path for core -> bank); SPLIT 2: the
    // same NoC (A/B check of the direction reasoning); SPLIT 0: ROLE 1 moves everything
    auto writes_mine = [&](uint32_t p) {
        return SPLIT == 1 ? (read_role[p % NB] != ROLE) : SPLIT == 2 ? (read_role[p % NB] == ROLE) : (ROLE == 1);
    };

    volatile tt_l1_ptr uint32_t* prog = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PROG));
    const uint32_t n_all = nrow * ncol;

    if constexpr (XCH >= 1) {
        if constexpr (ROLE == 1) {
            // rows >= C of every gather tile G' stay zero (peers write rows < C only: no race)
            const uint32_t gb = get_write_ptr(cb_gath);
            for (uint32_t r = 0; r < nrow; ++r) {
                for (uint32_t row = C; row < 32; ++row) {
                    const uint32_t o = gb + r * PB + (row / 16) * 2048 + (row % 16) * 64;
                    volatile tt_l1_ptr uint32_t* q0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o);
                    volatile tt_l1_ptr uint32_t* q1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o + 1024);
                    for (uint32_t k = 0; k < 16; ++k) {
                        q0[k] = 0;
                        q1[k] = 0;
                    }
                }
            }
        }
    }

    // ---- read phase ----
    {
        DeviceZoneScopedN("E7_RD_X");
        if constexpr (ROLE == 1) {
            cb_reserve_back(cb_g, ncol);
            uint32_t l1 = get_write_ptr(cb_g);
            for (uint32_t j = 0; j < ncol; ++j) {
                const uint64_t ga = gs.get_noc_addr(col0 + j);
                noc_async_read(ga, l1, 64);
                noc_async_read(ga + 512, l1 + 512, 64);
                l1 += TB;
            }
        }
        // cb_x is resident and only ROLE 0 pushes: both RISCs write tiles at base + i * TB
        const uint32_t xbase = get_write_ptr(cb_x);
        uint32_t chunk = 0;
        for (uint32_t i0 = 0; i0 < n_all; i0 += XB, ++chunk) {
            const uint32_t n = (n_all - i0) < XB ? (n_all - i0) : XB;
            if constexpr (ROLE == 0) {
                cb_reserve_back(cb_x, n);
            }
            for (uint32_t i = i0; i < i0 + n; ++i) {
                const uint32_t r = i / ncol, j = i - r * ncol;
                const uint32_t p = (row0 + r) * Ht + col0 + j;
                if (reads_mine(p)) {
                    noc_async_read_page(p, xs, xbase + i * TB);
                }
            }
            noc_async_read_barrier();
            if constexpr (ROLE == 1) {
                if (chunk == 0) {
                    cb_push_back(cb_g, ncol);
                }
                *prog = chunk + 1;
            } else {
                noc_semaphore_wait_min(prog, chunk + 1);
                cb_push_back(cb_x, n);
            }
        }
    }

    if constexpr (ROLE == 1) {
        if constexpr (XCH >= 1) {
            cb_reserve_back(cb_ones, 1);
            volatile tt_l1_ptr uint32_t* q = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
            for (uint32_t i = 0; i < 512; ++i) {
                q[i] = 0x3F803F80u;
            }
            cb_push_back(cb_ones, 1);
        }
        // reduce scaler: zeros, then row 0 of each face = 1/H (bf16)
        cb_reserve_back(cb_scaler, 1);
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
        cb_push_back(cb_scaler, 1);
    } else {
        DeviceZoneScopedN("E7_WR_PART");
        const uint32_t gath_base = get_write_ptr(cb_gath);
        for (uint32_t r = 0; r < nrow && XCH >= 1; ++r) {
            cb_wait_front(cb_part, 1);
            // row c of V (all rows of V are equal) -> row c of G' on every group core (2 x 64 B), then semaphore r
            // on each group core once the rows have landed (semaphores are re-initialized every launch: trace-safe)
            const uint32_t o = (c / 16) * 2048 + (c % 16) * 64;
            const uint32_t src = get_read_ptr(cb_part) + o;
            const uint32_t dst = gath_base + r * PB + o;
            const uint32_t sem = get_semaphore(r);
            if constexpr (XCH == 3) {
                // to the group's coordinator (core 0) only: rows then the count increment (same path and VC: ordered)
                const uint32_t px = get_arg_val<uint32_t>(peers), py = get_arg_val<uint32_t>(peers + 1);
                noc_async_write(src, get_noc_addr(px, py, dst), 64);
                noc_async_write(src + 1024, get_noc_addr(px, py, dst + 1024), 64);
                noc_semaphore_inc(get_noc_addr(px, py, sem), 1);
                noc_async_writes_flushed();
                if (c == 0) {
                    // coordinator: all C rows landed -> multicast the whole gather tile and the ready flag
                    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
                    noc_semaphore_wait(cnt, C);
                    noc_semaphore_set(cnt, 0);
                    const uint32_t tile = gath_base + r * PB;
                    const uint32_t rdy = get_semaphore(SEM_PROG + 1 + r);
                    if (C > 1) {
                        noc_async_write_multicast(tile, get_noc_multicast_addr(mx0, my0, mx1, my1, tile), PB, C - 1, true);
                        noc_semaphore_set_multicast(
                            get_semaphore(2 * SEM_PROG + 1), get_noc_multicast_addr(mx0, my0, mx1, my1, rdy), C - 1);
                    }
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy) = 1;
                }
            } else if constexpr (XCH == 1) {
                // multicast rows, write barrier, then the increments (different VC from multicast: needs the barrier)
                noc_async_write_multicast_loopback_src(src, get_noc_multicast_addr(mx0, my0, mx1, my1, dst), 64, C);
                noc_async_write_multicast_loopback_src(
                    src + 1024, get_noc_multicast_addr(mx0, my0, mx1, my1, dst + 1024), 64, C);
                noc_async_write_barrier();
                for (uint32_t q = 0; q < C; ++q) {
                    noc_semaphore_inc(
                        get_noc_addr(get_arg_val<uint32_t>(peers + 2 * q), get_arg_val<uint32_t>(peers + 2 * q + 1), sem),
                        1);
                }
            } else {
                // XCH 2: unicast rows then the increment to each peer: same source, destination, NoC and VC, so
                // the increment lands after the rows (no barrier)
                for (uint32_t q = 0; q < C; ++q) {
                    const uint32_t px = get_arg_val<uint32_t>(peers + 2 * q);
                    const uint32_t py = get_arg_val<uint32_t>(peers + 2 * q + 1);
                    noc_async_write(src, get_noc_addr(px, py, dst), 64);
                    noc_async_write(src + 1024, get_noc_addr(px, py, dst + 1024), 64);
                    noc_semaphore_inc(get_noc_addr(px, py, sem), 1);
                }
                noc_async_writes_flushed();
            }
            cb_pop_front(cb_part, 1);
        }
        for (uint32_t r = 0; r < nrow && XCH == 0; ++r) {
            cb_wait_front(cb_part, 1);
            const uint32_t src = get_read_ptr(cb_part);
            const uint32_t dst = gath_base + (r * C + c) * PB;
            noc_async_write_multicast_loopback_src(src, get_noc_multicast_addr(mx0, my0, mx1, my1, dst), PB, C);
            noc_async_write_barrier();
            const uint32_t sem = get_semaphore(r);
            for (uint32_t q = 0; q < C; ++q) {
                const uint32_t px = get_arg_val<uint32_t>(peers + 2 * q);
                const uint32_t py = get_arg_val<uint32_t>(peers + 2 * q + 1);
                noc_semaphore_inc(get_noc_addr(px, py, sem), 1);
            }
            cb_pop_front(cb_part, 1);
        }
    }

    // ---- write phase (and ROLE 1's gather, one row tile ahead of the compute's need) ----
    const uint32_t obase = get_read_ptr(cb_out);
    for (uint32_t r = 0; r < nrow; ++r) {
        if constexpr (ROLE == 1) {
            DeviceZoneScopedN("E7_RD_GATH");
            if constexpr (XCH >= 1) {
                cb_reserve_back(cb_gath, 1);
                volatile tt_l1_ptr uint32_t* sem =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(XCH == 3 ? SEM_PROG + 1 + r : r));
                noc_semaphore_wait(sem, XCH == 3 ? 1 : C);
                noc_semaphore_set(sem, 0);
                cb_push_back(cb_gath, 1);
            } else {
                cb_reserve_back(cb_gath, C);
                volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(r));
                noc_semaphore_wait(sem, C);
                noc_semaphore_set(sem, 0);
                cb_push_back(cb_gath, C);
            }
        }
        DeviceZoneScopedN("E7_WR_OUT");
        const uint32_t p0 = (row0 + r) * Ht + col0;
        for (uint32_t j0 = 0; j0 < ncol; j0 += WB) {
            const uint32_t n = (ncol - j0) < WB ? (ncol - j0) : WB;
            cb_wait_front(cb_out, r * ncol + j0 + n);
            for (uint32_t k = 0; k < n; ++k) {
                const uint32_t p = p0 + j0 + k;
                if (writes_mine(p)) {
                    noc_async_write_page(p, ys, obase + (r * ncol + j0 + k) * TB);
                }
            }
        }
    }
    noc_async_write_barrier();
    if constexpr (ROLE == 0) {
        noc_async_atomic_barrier();
    }
}
