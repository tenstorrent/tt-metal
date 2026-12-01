// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d block2d regime (Perf 1, tournament 3) — weight side + west half of the A gather (BRISC, NoC0).
//
// Weight: every core of a grid column computes the same N-slice [n0, n0 + nbc_w), so the column's injector (top
// row) reads the kt x nbc_w slice from DRAM once and multicasts it down the column (+y on NoC0, non-wrapping),
// then sets every receiver's semaphore to 1. Per-core DRAM reads of the slice measured 9-10 us on conv2d-017 vs
// the column multicast's ~2 us.
//
// Raw NoC multicast + semaphore instead of the Mcast helper (ttnn.Mcast / McastArgs): this is ONE single-shot
// transfer per column into a CB that is free at program start, with many injectors (one per column) at once;
// the helper's sender/receiver pair runs a receiver-ready handshake per step and one sender per group. With the
// handshake there is nothing to protect (the slot was never used) and it would add a round trip per column.
//
// A: this RISC reads the shard row's peers WEST of this core (their data flows +x on NoC0) into the staged
// cb_a layout and hands them to the reader with one cb_tok token.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/shard_local/kernels/gen_conv2d_zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
    constexpr uint32_t w_n_tiles = get_named_compile_time_arg_val("w_n_tiles");  // weight row pitch (N tiles)
    constexpr uint32_t wtb = get_named_compile_time_arg_val("w_tile_bytes");
    constexpr uint32_t itb = get_named_compile_time_arg_val("in_tile_bytes");
    constexpr uint32_t sem_w_id = get_named_compile_time_arg_val("sem_w");

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t in_addr = get_arg_val<uint32_t>(1);
    const uint32_t c = get_arg_val<uint32_t>(2);
    const uint32_t mr = get_arg_val<uint32_t>(3);
    const uint32_t m_lo = get_arg_val<uint32_t>(4);
    const uint32_t n0 = get_arg_val<uint32_t>(5);
    const uint32_t nbc_w = get_arg_val<uint32_t>(6);  // the column's weight slice width (0: idle column)
    const uint32_t is_injector = get_arg_val<uint32_t>(7);
    const uint32_t col_dests = get_arg_val<uint32_t>(8);  // receivers below the injector
    const uint32_t mx0 = get_arg_val<uint32_t>(9);
    const uint32_t my0 = get_arg_val<uint32_t>(10);
    const uint32_t mx1 = get_arg_val<uint32_t>(11);
    const uint32_t my1 = get_arg_val<uint32_t>(12);
    constexpr uint32_t peers_arg = 13;

    if (nbc_w == 0) {
        return;
    }
    constexpr auto w_args = TensorAccessorArgs<0>();
    const auto w_acc = TensorAccessor(w_args, w_addr, wtb);

    cb_reserve_back(cb_w, kt * nbc_w);
    const uint32_t wbase = get_write_ptr(cb_w);  // identical on every core (same CB layout)
    const uint32_t sem_addr = get_semaphore(sem_w_id);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    if (is_injector) {
        {
            MaybeDeviceZoneScope("b2d_w_read");
            for (uint32_t k = 0; k < kt; ++k) {
                for (uint32_t n = 0; n < nbc_w; ++n) {
                    noc_async_read(w_acc.get_noc_addr(k * w_n_tiles + n0 + n), wbase + (k * nbc_w + n) * wtb, wtb);
                }
            }
            noc_async_read_barrier();
        }
        if (col_dests > 0) {
            MaybeDeviceZoneScope("b2d_w_send");
            noc_async_write_multicast(
                wbase, get_noc_multicast_addr(mx0, my0, mx1, my1, wbase), kt * nbc_w * wtb, col_dests);
            noc_async_write_barrier();
            *sem = 1;
            noc_semaphore_set_multicast(sem_addr, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_addr), col_dests);
        }
    }
    if (mr > 0) {
        MaybeDeviceZoneScope("b2d_a_west");
        cb_reserve_back(cb_tok, 1);
        const uint32_t abase = get_write_ptr(cb_a);
        const uint32_t peer_bytes = mr * sk * itb;
        const uint32_t src_off = in_addr + m_lo * sk * itb;
        for (uint32_t cc = 0; cc < c; ++cc) {
            noc_async_read(
                get_noc_addr(
                    get_arg_val<uint32_t>(peers_arg + 2 * cc), get_arg_val<uint32_t>(peers_arg + 2 * cc + 1), src_off),
                abase + cc * peer_bytes,
                peer_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(cb_tok, 1);
    }
    if (!is_injector) {
        MaybeDeviceZoneScope("b2d_w_wait");
        noc_semaphore_wait(sem, 1);
    }
    cb_push_back(cb_w, kt * nbc_w);
    if (is_injector) {
        noc_async_write_barrier();  // the semaphore multicast has left before the kernel ends
    }
}
