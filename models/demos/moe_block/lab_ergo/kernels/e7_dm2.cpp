// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// LAB E7 data movement v2 (both DM RISCs; ROLE 0 = RISCV_0 / NOC 0, ROLE 1 = RISCV_1 / NOC 1), event driven so that a
// row tile's exchange and y writes overlap the next row tile's x reads. Same compile-time / runtime args as e7_dm.cpp;
// the exchange is the coordinator form (XCH 3 there):
//   every core: row c of V (its 32 partial row sums, 2 x 64 B) -> row c of the gather tile G' on the group's core 0,
//               then semaphore r (count) on core 0 (unicast, same path and VC: lands after the rows)
//   core 0    : count r == C -> multicast G' (4 KB, linked) + "ready r" (semaphore set multicast) to the group
//   ROLE 1    : ready r -> push cb_gath
// Page split: each x / y page moves on the NoC with the shorter bank <-> core path (see e7_dm.cpp).
// Between read chunks each RISC services its pending work without blocking: sending partials, coordinating, pushing
// gather tiles, writing finished y tiles.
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
    constexpr uint32_t RSPLIT = get_compile_time_arg_val(9);  // reads: 0 shorter path, 1 alternate, 2 all NOC 1,
                                                              // 3 all NOC 0, 4 1/3 on NOC 0, 5 by SPLIT (legacy),
                                                              // 6 / 7: 1/4 / 1/3 on NOC 1
    constexpr uint32_t ROLE = get_compile_time_arg_val(10);
    constexpr uint32_t SEM_PROG = get_compile_time_arg_val(11);  // = rmax
    constexpr uint32_t SPLIT = get_compile_time_arg_val(12);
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
    const uint32_t lt = get_arg_val<uint32_t>(a++);  // bit 0: left half of the grid, bit 1: top half
    const uint32_t left = lt & 1, top = (lt >> 1) & 1;
    const uint32_t mx0 = get_arg_val<uint32_t>(a++);
    const uint32_t my0 = get_arg_val<uint32_t>(a++);
    const uint32_t mx1 = get_arg_val<uint32_t>(a++);
    const uint32_t my1 = get_arg_val<uint32_t>(a++);
    const uint32_t cx = get_arg_val<uint32_t>(a++);  // coordinator (group core 0) NoC x, y
    const uint32_t cy = get_arg_val<uint32_t>(a++);

    const auto xs = TensorAccessor(x_args, x_addr);
    const auto gs = TensorAccessor(g_args, g_addr);
    const auto ys = TensorAccessor(y_args, y_addr);
    constexpr uint32_t TB = 2048;
    constexpr uint32_t PB = 4096;

    constexpr uint32_t NB = NUM_DRAM_BANKS;
    uint32_t read_role[NB];
    {
        constexpr uint32_t M = (1 << NOC_ADDR_NODE_ID_BITS) - 1;
        const uint32_t x_west = (uint32_t)((xs.get_noc_addr(0) >> NOC_ADDR_LOCAL_BITS) & M);
        for (uint32_t b = 0; b < NB; ++b) {
            const bool west = ((uint32_t)((xs.get_noc_addr(b) >> NOC_ADDR_LOCAL_BITS) & M)) == x_west;
            read_role[b] = SPLIT ? ((west == (left != 0)) ? 0 : 1) : 1;
        }
    }
    // SPLIT 1: reads and writes by the shorter bank <-> core path; 3: reads so, writes alternate NoCs page by page
    // (balances the 4 NoC funnels into the 2 DRAM columns); 4: both alternate; 0: ROLE 1 moves everything
    auto reads_mine = [&](uint32_t p) {
        if constexpr (RSPLIT == 0) {
            return read_role[p % NB] == ROLE;
        } else if constexpr (RSPLIT == 1) {
            return ((p / NB) & 1) == ROLE;
        } else if constexpr (RSPLIT == 2 || RSPLIT == 3) {
            return ROLE == (RSPLIT == 2 ? 1u : 0u);
        } else if constexpr (RSPLIT == 4) {
            return (((p / NB) % 3) == 0 ? 0u : 1u) == ROLE;
        } else if constexpr (RSPLIT == 6 || RSPLIT == 7) {  // 1/4 (6) or 1/3 (7) on NOC 1, the rest on NOC 0
            constexpr uint32_t m = RSPLIT == 6 ? 4 : 3;
            return (((p / NB) % m) == 0 ? 1u : 0u) == ROLE;
        } else {
            return SPLIT >= 4 ? (((p / NB) & 1) == ROLE) : (read_role[p % NB] == ROLE);
        }
    };
    auto writes_mine = [&](uint32_t p) {
        if constexpr (SPLIT == 5) {  // whole core's writes on NOC 1 in the top half, NOC 0 in the bottom half
            return (top ? 1u : 0u) == ROLE;
        }
        if constexpr (SPLIT == 8 || SPLIT == 9) {  // 1/3 (8) or 1/4 (9) of the writes on NOC 0, the rest on NOC 1
            constexpr uint32_t m = SPLIT == 8 ? 3 : 4;
            return (((p / NB) % m) == 0 ? 0u : 1u) == ROLE;
        }
        if constexpr (SPLIT == 6 || SPLIT == 7) {  // every write on NOC 1 (6) / NOC 0 (7)
            return ROLE == (SPLIT == 6 ? 1u : 0u);
        }
        return SPLIT >= 3 ? (((p / NB) & 1) == ROLE) : SPLIT ? (read_role[p % NB] != ROLE) : (ROLE == 1);
    };

    volatile tt_l1_ptr uint32_t* prog = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PROG));
    const uint32_t n_all = nrow * ncol;
    const uint32_t gath_base = get_write_ptr(cb_gath);
    const uint32_t xbase = get_write_ptr(cb_x);
    const uint32_t obase = get_read_ptr(cb_out);

    if constexpr (ROLE == 1) {
        // rows >= C of the coordinator's gather tiles stay zero (the multicast carries them to the group)
        if (c == 0) {
            for (uint32_t r = 0; r < nrow; ++r) {
                for (uint32_t row = C; row < 32; ++row) {
                    const uint32_t o = gath_base + r * PB + (row / 16) * 2048 + (row % 16) * 64;
                    volatile tt_l1_ptr uint32_t* q0 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o);
                    volatile tt_l1_ptr uint32_t* q1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(o + 1024);
                    for (uint32_t k = 0; k < 16; ++k) {
                        q0[k] = 0;
                        q1[k] = 0;
                    }
                }
            }
        }
        // g row 0 of the core's column tiles
        cb_reserve_back(cb_g, ncol);
        uint32_t l1 = get_write_ptr(cb_g);
        for (uint32_t j = 0; j < ncol; ++j) {
            const uint64_t ga = gs.get_noc_addr(col0 + j);
            noc_async_read(ga, l1, 64);
            noc_async_read(ga + 512, l1 + 512, 64);
            l1 += TB;
        }
    }

    // ---- pending work, serviced between read chunks and drained at the end ----
    uint32_t part_sent = 0, coord_done = 0, gath_pushed = 0, y_done = 0;
    bool consts_done = false;
    auto service = [&]() {
        if constexpr (ROLE == 0) {
            if (part_sent < nrow && cb_pages_available_at_front(cb_part, 1)) {
                const uint32_t r = part_sent;
                const uint32_t o = (c / 16) * 2048 + (c % 16) * 64;
                const uint32_t src = get_read_ptr(cb_part) + o;
                const uint32_t dst = gath_base + r * PB + o;
                noc_async_write(src, get_noc_addr(cx, cy, dst), 64);
                noc_async_write(src + 1024, get_noc_addr(cx, cy, dst + 1024), 64);
                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(r)), 1);
                noc_async_writes_flushed();
                cb_pop_front(cb_part, 1);
                ++part_sent;
            }
            if (c == 0 && coord_done < nrow) {
                const uint32_t r = coord_done;
                volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(r));
                invalidate_l1_cache();
                if (*cnt == C) {
                    *cnt = 0;
                    const uint32_t tile = gath_base + r * PB;
                    const uint32_t rdy = get_semaphore(SEM_PROG + 1 + r);
                    if (C > 1) {
                        noc_async_write_multicast(tile, get_noc_multicast_addr(mx0, my0, mx1, my1, tile), PB, C - 1, true);
                        noc_semaphore_set_multicast(
                            get_semaphore(2 * SEM_PROG + 1), get_noc_multicast_addr(mx0, my0, mx1, my1, rdy), C - 1);
                    }
                    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rdy) = 1;
                    ++coord_done;
                }
            }
        } else {
            if (gath_pushed < nrow) {
                volatile tt_l1_ptr uint32_t* rdy =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_PROG + 1 + gath_pushed));
                invalidate_l1_cache();
                if (*rdy == 1) {
                    *rdy = 0;
                    cb_reserve_back(cb_gath, 1);
                    cb_push_back(cb_gath, 1);
                    ++gath_pushed;
                }
            }
        }
        // y tiles the compute has finished (cb_out is resident and never popped)
        while (y_done < n_all && cb_pages_available_at_front(cb_out, y_done + 1)) {
            const uint32_t r = y_done / ncol, j = y_done - r * ncol;
            const uint32_t p = (row0 + r) * Ht + col0 + j;
            if (writes_mine(p)) {
                noc_async_write_page(p, ys, obase + y_done * TB);
            }
            ++y_done;
        }
    };

    // ---- reads (both RISCs, their own pages), ROLE 0 pushes ----
    {
        DeviceZoneScopedN("E7_RD_X");
        uint32_t chunk = 0;
        for (uint32_t r = 0; r < nrow; ++r) {
            for (uint32_t j0 = 0; j0 < ncol; j0 += XB, ++chunk) {
                const uint32_t n = (ncol - j0) < XB ? (ncol - j0) : XB;
                const uint32_t i0 = r * ncol + j0;
                if constexpr (ROLE == 0) {
                    cb_reserve_back(cb_x, n);
                }
                const uint32_t p0 = (row0 + r) * Ht + col0 + j0;
                for (uint32_t k = 0; k < n; ++k) {
                    if (reads_mine(p0 + k)) {
                        noc_async_read_page(p0 + k, xs, xbase + (i0 + k) * TB);
                    }
                }
                noc_async_read_barrier();
                if constexpr (ROLE == 1) {
                    if (chunk == 0) {
                        cb_push_back(cb_g, ncol);
                    }
                    *prog = chunk + 1;
                    if (!consts_done) {
                        consts_done = true;
                        cb_reserve_back(cb_ones, 1);
                        volatile tt_l1_ptr uint32_t* q =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
                        for (uint32_t i = 0; i < 512; ++i) {
                            q[i] = 0x3F803F80u;
                        }
                        cb_push_back(cb_ones, 1);
                        cb_reserve_back(cb_scaler, 1);
                        volatile tt_l1_ptr uint32_t* p =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_scaler));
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
                    }
                } else {
                    noc_semaphore_wait_min(prog, chunk + 1);
                    cb_push_back(cb_x, n);
                }
                service();
            }
        }
    }
    {
        DeviceZoneScopedN("E7_DRAIN");
        while (true) {
            service();
            bool done = y_done == n_all;
            if constexpr (ROLE == 0) {
                done = done && part_sent == nrow && (c != 0 || coord_done == nrow);
            } else {
                done = done && gath_pushed == nrow;
            }
            if (done) {
                break;
            }
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
