// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// block2d bench — weight side + output (BRISC). Core (r, c) owns N-tiles [n0, n0 + nbc).
//   w_mcast = 0: every core reads its own kt x nbc weight slice from DRAM.
//   w_mcast = 1: the column's injector (row w_inj_row) reads the slice once and multicasts it down the
//                column (non-loopback), then sets every receiver's semaphore to 1. Single-shot into a CB
//                that is free at program start: no receiver-ready handshake.
//   out_local = 0: output tiles go to the DRAM-interleaved output (TensorAccessor page = mt * out_ct + nt).
//   out_local = 1: the output CB is backed by this core's output shard; nothing to write.
// Raw NoC calls: the Mcast helper's handshake is per step; this is one single-shot column transfer.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t sm = get_named_compile_time_arg_val("sm");
    constexpr uint32_t n_tiles = get_named_compile_time_arg_val("n_tiles");  // weight N tiles (row pitch)
    constexpr uint32_t out_ct = get_named_compile_time_arg_val("out_ct");
    constexpr uint32_t wtb = get_named_compile_time_arg_val("w_tile_bytes");
    constexpr uint32_t otb = get_named_compile_time_arg_val("out_tile_bytes");
    constexpr uint32_t w_mcast = get_named_compile_time_arg_val("w_mcast");
    constexpr uint32_t out_local = get_named_compile_time_arg_val("out_local");
    constexpr uint32_t sem_w_id = get_named_compile_time_arg_val("sem_w");
    constexpr uint32_t a_split = get_named_compile_time_arg_val("a_split");
    constexpr uint32_t out_on_reader = get_named_compile_time_arg_val("out_on_reader");
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_tok = get_named_compile_time_arg_val("cb_tok");
    constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
    constexpr uint32_t nx = get_named_compile_time_arg_val("nx");
    constexpr uint32_t itb = get_named_compile_time_arg_val("in_tile_bytes");

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t r = get_arg_val<uint32_t>(2);
    const uint32_t mr = get_arg_val<uint32_t>(3);
    const uint32_t n0 = get_arg_val<uint32_t>(4);
    const uint32_t nbc = get_arg_val<uint32_t>(5);
    const uint32_t is_injector = get_arg_val<uint32_t>(6);
    const uint32_t col_dests = get_arg_val<uint32_t>(7);  // receivers (excluding the injector)
    uint32_t mx0 = get_arg_val<uint32_t>(8);
    uint32_t my0 = get_arg_val<uint32_t>(9);
    uint32_t mx1 = get_arg_val<uint32_t>(10);
    uint32_t my1 = get_arg_val<uint32_t>(11);

    constexpr auto w_args = TensorAccessorArgs<0>();
    constexpr auto o_args = TensorAccessorArgs<w_args.next_compile_time_args_offset()>();
    const auto w_acc = TensorAccessor(w_args, w_addr, wtb);
    const auto o_acc = TensorAccessor(o_args, out_addr, otb);

    if (nbc == 0) {
        return;
    }
    // ---- weight slice -> cb_w ([kt][nbc] row-major); A half (a_split) ----
    cb_reserve_back(cb_w, kt * nbc);
    const uint32_t wbase = get_write_ptr(cb_w);
    const uint32_t sem_addr = get_semaphore(sem_w_id);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    if (w_mcast == 0 || is_injector) {
        MaybeDeviceZoneScope("b2d_w_read");
        for (uint32_t k = 0; k < kt; ++k) {
            for (uint32_t n = 0; n < nbc; ++n) {
                noc_async_read(w_acc.get_noc_addr(k * n_tiles + n0 + n), wbase + (k * nbc + n) * wtb, wtb);
            }
        }
        noc_async_read_barrier();
    }
    if (w_mcast != 0 && is_injector && col_dests > 0) {
        MaybeDeviceZoneScope("b2d_w_send");
        if (noc_index == 1) {
            uint32_t t = mx0;
            mx0 = mx1;
            mx1 = t;
            t = my0;
            my0 = my1;
            my1 = t;
        }
        noc_async_write_multicast(wbase, get_noc_multicast_addr(mx0, my0, mx1, my1, wbase), kt * nbc * wtb, col_dests);
        noc_async_write_barrier();
        *sem = 1;
        noc_semaphore_set_multicast(sem_addr, get_noc_multicast_addr(mx0, my0, mx1, my1, sem_addr), col_dests);
    }
    if (a_split && mr > 0) {
        // A split (staged layout): this RISC reads the peer shards whose data flows along its own NoC's
        // direction (NoC0 +x: peers west of c; NoC1 -x: peers east of c); the reader takes the rest + own.
        MaybeDeviceZoneScope("b2d_a_half");
        cb_reserve_back(cb_tok, 1);
        const uint32_t in_addr = get_arg_val<uint32_t>(12);
        const uint32_t c = get_arg_val<uint32_t>(13);
        const uint32_t abase = get_write_ptr(cb_a);
        for (uint32_t cc = 0; cc < nx; ++cc) {
            if (noc_index == 0 ? cc < c : cc > c) {
                noc_async_read(
                    get_noc_addr(
                        get_arg_val<uint32_t>(14 + 2 * cc),
                        get_arg_val<uint32_t>(15 + 2 * cc),
                        in_addr + get_arg_val<uint32_t>(14 + 2 * nx) * sk * itb),
                    abase + cc * mr * sk * itb,
                    mr * sk * itb);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_tok, 1);
    }
    if (w_mcast != 0 && !is_injector) {
        MaybeDeviceZoneScope("b2d_w_wait");
        noc_semaphore_wait(sem, 1);
    }
    cb_push_back(cb_w, kt * nbc);
    MaybeDeviceZoneScope("b2d_out");

    // ---- output ----
    if constexpr (out_on_reader) {
        return;
    }
    if constexpr (out_local == 0) {
        for (uint32_t i = 0; i < mr; ++i) {
            cb_wait_front(cb_out, nbc);
            const uint32_t l1 = get_read_ptr(cb_out);
            const uint32_t mt = r * sm + get_arg_val<uint32_t>(14 + 2 * nx) + i;
            for (uint32_t n = 0; n < nbc; ++n) {
                noc_async_write(l1 + n * otb, o_acc.get_noc_addr(mt * out_ct + n0 + n), otb);
            }
            noc_async_writes_flushed();
            cb_pop_front(cb_out, nbc);
        }
        noc_async_write_barrier();
    } else {
        cb_wait_front(cb_out, mr * nbc);
    }
}
