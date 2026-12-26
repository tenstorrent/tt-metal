// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker writer (RISCV_0 / NoC1), row-striped normalize (perf experiment norm_row_striped).
//
// Two jobs, interleaved so neither can block the other:
//  ship  (stats cores) each of my stats rows' 1/RMS tile (ex2pe after the column broadcast, fp32) goes into ring slot
//        (t / R) % S of cb_rinv on every worker of the row's group (cb_rinv sits at the same L1 address on every
//        worker), by one NoC multicast per rectangle of the group (loopback when I am inside it; a 1x1 rectangle is a
//        unicast), then, after the write barrier, the slot flag (a program semaphore) is set to the row's generation
//        (t / R) / S + 1 the same way. With one row group every Tensix core of the grid receives (two rectangles, split
//        at the non-Tensix columns; every core carries the same CB set and semaphores). A row whose slot is being
//        reused within the call (local row >= S) first waits until every worker of the group has freed the slot (its
//        "free" counter in my scratch reaches Cg; re-armed by decrement).
//  out   my stripe of every row of my group, written in place (flattened gathered tile index == output page).
// The writer never blocks on one job while the other has work: waiting for output tiles it keeps trying to ship
// (my own normalize may be what frees the slot my next ship waits for).
//
// Raw code: NoC multicast of the 1/RMS tile and flag (noc_async_write_multicast[_loopback_src],
// noc_semaphore_set_multicast[_loopback_src]). The kernel_lib multicast channel (ttnn/cpp/ttnn/kernel_lib/mcast) has
// one fixed or rotating sender per rectangular receiver group with its own handshake; here every stats core is a
// sender to the same irregular (port / hub holes) receiver set, in row-completion order, with a slot ring whose
// flow control is folded into the normalize (the reader's "free" increment), which that channel does not express.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_striped_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_ex2pe = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rinv = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t GWt = get_compile_time_arg_val(3);
    constexpr uint32_t norm_block = get_compile_time_arg_val(4);
    constexpr uint32_t sem_src = get_compile_time_arg_val(5);  // staging word of the flag multicast
    constexpr uint32_t Mt = get_compile_time_arg_val(6);
    constexpr uint32_t R = get_compile_time_arg_val(7);
    constexpr uint32_t S = get_compile_time_arg_val(8);
    constexpr auto out_args = TensorAccessorArgs<9>();

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t n_stats_rows = get_arg_val<uint32_t>(a++);
    const uint32_t grp = get_arg_val<uint32_t>(a++);
    const uint32_t Cg = get_arg_val<uint32_t>(a++);
    const uint32_t jw = get_arg_val<uint32_t>(a++);
    const uint32_t counters = get_arg_val<uint32_t>(a++);
    const uint32_t free_base = get_arg_val<uint32_t>(a++);
    const uint32_t flag_base = get_arg_val<uint32_t>(a++);  // semaphore id of slot 0's flag
    const uint32_t self_xy = get_arg_val<uint32_t>(a++);
    // then per stats row: need, slot, generation, n_rects, n_rects x (start xy, end xy)  (xy = x << 16 | y, virtual)

    // ---------------------------------------------------------------- ship state
    const uint32_t rinv_base = get_write_ptr(cb_rinv);  // never moved on this RISC: the CB's base address
    const uint32_t f32_tile = get_tile_size(cb_ex2pe);
    const uint32_t one_addr = get_semaphore(sem_src);  // staging word: the generation being set
    const uint32_t self_x = self_xy >> 16, self_y = self_xy & 0xffff;
    uint32_t k = 0;  // next stats row to ship
    size_t ka = a;   // its args
    auto try_ship = [&]() {
        while (k < n_stats_rows) {
            const uint32_t need = get_arg_val<uint32_t>(ka);
            volatile tt_l1_ptr uint32_t* freed =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + (free_base + k) * 4);
            if (need > 0 && *freed < need) {
                return;
            }
            if (!cb_pages_available_at_front(cb_ex2pe, 1)) {
                return;
            }
            MaybeDeviceZoneScope("AGR-WR-RINV");
            if (need > 0) {
                noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(freed)), 0u - need);  // re-arm
            }
            const uint32_t slot = get_arg_val<uint32_t>(ka + 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(one_addr) = get_arg_val<uint32_t>(ka + 2);
            const uint32_t n_rects = get_arg_val<uint32_t>(ka + 3);
            const uint32_t src = get_read_ptr(cb_ex2pe);
            const uint32_t dst = rinv_base + slot * f32_tile;
            const uint32_t flag = get_semaphore(flag_base + slot);
            for (uint32_t pass = 0; pass < 2; ++pass) {  // 0: the tile, 1: the flag (after the write barrier)
                for (uint32_t r = 0; r < n_rects; ++r) {
                    const uint32_t s0 = get_arg_val<uint32_t>(ka + 4 + 2 * r);
                    const uint32_t s1 = get_arg_val<uint32_t>(ka + 5 + 2 * r);
                    uint32_t xs = s0 >> 16, ys = s0 & 0xffff, xe = s1 >> 16, ye = s1 & 0xffff;
                    const uint32_t l1 = pass == 0 ? dst : flag;
                    if (xs == xe && ys == ye) {
                        if (pass == 0) {
                            noc_async_write(src, get_noc_addr(xs, ys, l1), f32_tile);
                        } else {
                            noc_semaphore_set_remote(one_addr, get_noc_addr(xs, ys, l1));
                        }
                        continue;
                    }
                    const bool self_in = self_x >= xs && self_x <= xe && self_y >= ys && self_y <= ye;
                    const uint32_t n_dests = (xe - xs + 1) * (ye - ys + 1);
                    if (noc_index == 1) {  // NoC1 multicast: start / end corners swapped
                        const uint32_t tx = xs, ty = ys;
                        xs = xe;
                        ys = ye;
                        xe = tx;
                        ye = ty;
                    }
                    const uint64_t mc = get_noc_multicast_addr(xs, ys, xe, ye, l1);
                    if (pass == 0) {
                        if (self_in) {
                            noc_async_write_multicast_loopback_src(src, mc, f32_tile, n_dests);
                        } else {
                            noc_async_write_multicast(src, mc, f32_tile, n_dests);
                        }
                    } else {
                        if (self_in) {
                            noc_semaphore_set_multicast_loopback_src(one_addr, mc, n_dests);
                        } else {
                            noc_semaphore_set_multicast(one_addr, mc, n_dests);
                        }
                    }
                }
                if (pass == 0) {
                    MaybeDeviceZoneScope("AGR-WR-MC-TILE-BAR");
                    noc_async_write_barrier();
                } else {
                    MaybeDeviceZoneScope("AGR-WR-MC-FLAG-BAR");
                    noc_async_write_barrier();
                }
            }
            cb_pop_front(cb_ex2pe, 1);
            ka += 4 + 2 * n_rects;
            ++k;
        }
    };

    // ---------------------------------------------------------------- my stripe of every row of my group
    {
        MaybeDeviceZoneScope("AGR-WR-OUT");
        const uint32_t tile_bytes = get_tile_size(cb_out);
        const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
        const uint32_t rows = stripe_rows(Mt, R, grp, Cg);
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t t = grp + i * R;
            const StripeRow sr = stripe_row(i, GWt, Cg, jw);
            for (uint32_t m = 0; m < sr.n; m += norm_block) {
                const uint32_t n = (sr.n - m) < norm_block ? (sr.n - m) : norm_block;
                const uint32_t cbase = sr.c0 + m * Cg;
                while (!cb_pages_available_at_front(cb_out, norm_block)) {
                    try_ship();
                }
                uint32_t rptr = get_read_ptr(cb_out);
#ifndef AGR_ABL_NORM_DM
                for (uint32_t u = 0; u < n; ++u) {
                    noc_async_write(rptr, out.get_noc_addr(t * GWt + cbase + u * Cg), tile_bytes);
                    rptr += tile_bytes;
                }
#endif
                noc_async_write_barrier();
                cb_pop_front(cb_out, norm_block);
            }
        }
    }
    while (k < n_stats_rows) {
        try_ship();
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
