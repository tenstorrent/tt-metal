// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), stream norm, writer. Sends the worker's partial sum of squares into its
// stream reducer's cb_gather (slot = the worker's index in the stream; the CB sits at one L1 address on every core) and
// raises the reducer's sem_gather. The reducer also sends its 1 / rms tile into the cb_rin of each worker of the stream
// and raises their sem_r. Then every worker writes its normalized tiles.
//
// Last, it sends tile j of its di partial into its slot (its index in its worker group) of its group's di reducer j's
// cb_dgather and raises that reducer's sem_d.
//
// fuse_write (Task 113, the boundary's write stage): first, the worker's tpc tiles of the new residual h' (cb_hout) go
// to the h' tensor, at the same pages as the residual's.
//
// mcast_rms (the merged read, QWEN38_HC_READ_V2): the stream reducer multicasts its 1 / rms tile to the stream's
// other workers (NoC rectangles, mcast_rects.h) and sets their sem_r to 1 with one multicast per rectangle (from
// sem_one, a semaphore that is 1 on every worker); its own copy goes by a local NoC write as before.
//
// fuse_gate (the merged read): xn is not written out (it stays in L1 for the gate stage), and after the di partials
// the stream gather of program B (gate_writer.cpp): a worker of stream s > 0 sends its tpc gated tiles into slots
// (s - 1) * tpc .. of its column owner's cb_sgather and raises the owner's sem_s; the owner (the stream-0 worker of the
// hidden columns) writes the summed block-input tiles (cb_mixed) to x.
//
// Named compile-time args: tpc, cps, ndi, cb_part, cb_gather, cb_r, cb_rin, cb_out, cb_dpart, cb_dgather, sem_gather,
// sem_r, sem_d, fuse_write, cb_hout, mcast_rms, sem_one, max_rects, fuse_gate, cb_gated, cb_sgather, cb_mixed, sem_s,
// streams.
// Compile-time args: TensorAccessorArgs of the output (xn; with fuse_gate a placeholder, never written), then of h'
// (without fuse_write a placeholder, never written), then of x (without fuse_gate a placeholder), from 0.
// Runtime args: 0 output addr, 1 first tile, 2-3 stream reducer NoC x, y, 4 slot, 5 is reducer, 6 slot in the group's
// di reducers, 7.. the NoC x, y of the group's ndi di reducers, then the stream's workers: without mcast_rms (stream
// reducer only) the NoC x, y of each of its cps workers, with mcast_rms (every worker; zero but on the reducer) a
// mcast_rects.h block of the stream's workers; then (fuse_write) the h' addr; then (fuse_gate) x addr, first x tile,
// is owner, stream, owner NoC x, y.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "mcast_rects.h"
#include "tools/profiler/kernel_profiler.hpp"

void kernel_main() {
    const uint32_t out_addr = get_arg_val<uint32_t>(0);
    const uint32_t first = get_arg_val<uint32_t>(1);
    const uint32_t reducer_x = get_arg_val<uint32_t>(2);
    const uint32_t reducer_y = get_arg_val<uint32_t>(3);
    const uint32_t slot = get_arg_val<uint32_t>(4);
    const bool is_reducer = get_arg_val<uint32_t>(5) != 0;
    const uint32_t dslot = get_arg_val<uint32_t>(6);

    constexpr uint32_t tpc = get_named_compile_time_arg_val("tpc");
    constexpr uint32_t cps = get_named_compile_time_arg_val("cps");
    constexpr uint32_t cb_part = get_named_compile_time_arg_val("cb_part");
    constexpr uint32_t cb_gather = get_named_compile_time_arg_val("cb_gather");
    constexpr uint32_t cb_r = get_named_compile_time_arg_val("cb_r");
    constexpr uint32_t cb_rin = get_named_compile_time_arg_val("cb_rin");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t sem_gather = get_named_compile_time_arg_val("sem_gather");
    constexpr uint32_t sem_r = get_named_compile_time_arg_val("sem_r");
    constexpr uint32_t ndi = get_named_compile_time_arg_val("ndi");
    constexpr uint32_t cb_dpart = get_named_compile_time_arg_val("cb_dpart");
    constexpr uint32_t cb_dgather = get_named_compile_time_arg_val("cb_dgather");
    constexpr uint32_t sem_d = get_named_compile_time_arg_val("sem_d");
    constexpr uint32_t di_xy = 7;                    // first arg of the di reducers' NoC x, y
    constexpr uint32_t stream_xy = di_xy + 2 * ndi;  // first arg of the stream workers' NoC x, y
    constexpr auto out_args = TensorAccessorArgs<0>();
    const auto out = TensorAccessor(out_args, out_addr);
    constexpr auto hout_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto x_args = TensorAccessorArgs<hout_args.next_compile_time_args_offset()>();
    constexpr bool fuse_write = get_named_compile_time_arg_val("fuse_write") != 0;
    constexpr uint32_t cb_hout = get_named_compile_time_arg_val("cb_hout");
    constexpr bool mcast_rms = get_named_compile_time_arg_val("mcast_rms") != 0;
    constexpr uint32_t sem_one = get_named_compile_time_arg_val("sem_one");
    constexpr uint32_t max_rects = get_named_compile_time_arg_val("max_rects");
    constexpr bool fuse_gate = get_named_compile_time_arg_val("fuse_gate") != 0;
    constexpr uint32_t rect_args = 1 + hc_mcast::RECT_FIELDS * max_rects;
    // The args after the stream's workers: the h' addr (fuse_write), then the gate stage's (fuse_gate).
    const uint32_t tail_arg = mcast_rms ? stream_xy + rect_args : stream_xy + (is_reducer ? 2 * cps : 0);
    const uint32_t gate_arg = tail_arg + (fuse_write ? 1 : 0);

    if constexpr (fuse_write) {
        const uint32_t hout_arg = tail_arg;
        const auto hout = TensorAccessor(hout_args, get_arg_val<uint32_t>(hout_arg));
        const uint32_t hout_bytes = get_tile_size(cb_hout);
        cb_wait_front(cb_hout, tpc);
        const uint32_t hout_l1 = get_read_ptr(cb_hout);
        for (uint32_t i = 0; i < tpc; ++i) {
            noc_async_write_page(first + i, hout, hout_l1 + i * hout_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_hout, tpc);
    }

    // The CBs' base addresses (this RISC never moves their write pointers).
    const uint32_t gather_base = get_write_ptr(cb_gather);
    const uint32_t rin_base = get_write_ptr(cb_rin);
    const uint32_t dgather_base = get_write_ptr(cb_dgather);

    const uint32_t part_bytes = get_tile_size(cb_part);
    cb_wait_front(cb_part, 1);
    noc_async_write(
        get_read_ptr(cb_part), get_noc_addr(reducer_x, reducer_y, gather_base + slot * part_bytes), part_bytes);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(reducer_x, reducer_y, get_semaphore(sem_gather)), 1);
    cb_pop_front(cb_part, 1);

    if (is_reducer && mcast_rms) {
        DeviceZoneScopedN("V2-mcast-rms");
        const uint32_t r_bytes = get_tile_size(cb_r);
        cb_wait_front(cb_r, 1);
        const uint32_t r_l1 = get_read_ptr(cb_r);
        const uint32_t rects = hc_mcast::rect_count<max_rects>(stream_xy);
        for (uint32_t r = 0; r < rects; ++r) {
            const hc_mcast::Rect dst = hc_mcast::rect(stream_xy, r);
            noc_async_write_multicast(r_l1, hc_mcast::mcast_addr(dst, rin_base), r_bytes, dst.dests);
        }
        noc_async_write(r_l1, get_noc_addr(reducer_x, reducer_y, rin_base), r_bytes);  // its own (it is the reducer)
        noc_async_write_barrier();  // the tile is in every worker's cb_rin before its sem_r moves
        for (uint32_t r = 0; r < rects; ++r) {
            const hc_mcast::Rect dst = hc_mcast::rect(stream_xy, r);
            noc_semaphore_set_multicast(
                get_semaphore(sem_one), hc_mcast::mcast_addr(dst, get_semaphore(sem_r)), dst.dests);
        }
        noc_semaphore_inc(get_noc_addr(reducer_x, reducer_y, get_semaphore(sem_r)), 1);
        noc_async_write_barrier();  // the multicast sets have left (they read sem_one)
        cb_pop_front(cb_r, 1);
    } else if (is_reducer) {
        const uint32_t r_bytes = get_tile_size(cb_r);
        cb_wait_front(cb_r, 1);
        const uint32_t r_l1 = get_read_ptr(cb_r);
        for (uint32_t j = 0; j < cps; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(stream_xy + 2 * j),
                           y = get_arg_val<uint32_t>(stream_xy + 1 + 2 * j);
            noc_async_write(r_l1, get_noc_addr(x, y, rin_base), r_bytes);
        }
        noc_async_write_barrier();
        for (uint32_t j = 0; j < cps; ++j) {
            const uint32_t x = get_arg_val<uint32_t>(stream_xy + 2 * j),
                           y = get_arg_val<uint32_t>(stream_xy + 1 + 2 * j);
            noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem_r)), 1);
        }
        cb_pop_front(cb_r, 1);
    }

    if constexpr (!fuse_gate) {  // with fuse_gate xn stays in L1 (the compute's cb_xn) for the gate stage
        const uint32_t out_bytes = get_tile_size(cb_out);
        cb_wait_front(cb_out, tpc);
        const uint32_t out_l1 = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < tpc; ++i) {
            noc_async_write_page(first + i, out, out_l1 + i * out_bytes);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, tpc);
    }

    const uint32_t d_bytes = get_tile_size(cb_dpart);
    cb_wait_front(cb_dpart, ndi);
    const uint32_t d_l1 = get_read_ptr(cb_dpart);
    for (uint32_t j = 0; j < ndi; ++j) {
        const uint32_t x = get_arg_val<uint32_t>(di_xy + 2 * j), y = get_arg_val<uint32_t>(di_xy + 1 + 2 * j);
        noc_async_write(d_l1 + j * d_bytes, get_noc_addr(x, y, dgather_base + dslot * d_bytes), d_bytes);
    }
    noc_async_write_barrier();
    for (uint32_t j = 0; j < ndi; ++j) {
        const uint32_t x = get_arg_val<uint32_t>(di_xy + 2 * j), y = get_arg_val<uint32_t>(di_xy + 1 + 2 * j);
        noc_semaphore_inc(get_noc_addr(x, y, get_semaphore(sem_d)), 1);
    }
    cb_pop_front(cb_dpart, ndi);
    noc_async_atomic_barrier();

    if constexpr (fuse_gate) {
        constexpr uint32_t cb_gated = get_named_compile_time_arg_val("cb_gated");
        constexpr uint32_t cb_sgather = get_named_compile_time_arg_val("cb_sgather");
        constexpr uint32_t cb_mixed = get_named_compile_time_arg_val("cb_mixed");
        constexpr uint32_t sem_s = get_named_compile_time_arg_val("sem_s");
        constexpr uint32_t streams = get_named_compile_time_arg_val("streams");
        const auto x = TensorAccessor(x_args, get_arg_val<uint32_t>(gate_arg));
        const uint32_t first_x = get_arg_val<uint32_t>(gate_arg + 1);
        const bool is_owner = get_arg_val<uint32_t>(gate_arg + 2) != 0;
        const uint32_t stream = get_arg_val<uint32_t>(gate_arg + 3);
        const uint32_t owner_x = get_arg_val<uint32_t>(gate_arg + 4);
        const uint32_t owner_y = get_arg_val<uint32_t>(gate_arg + 5);
        if (is_owner) {
            const uint32_t x_bytes = get_tile_size(cb_mixed);
            cb_wait_front(cb_mixed, tpc);
            const uint32_t x_l1 = get_read_ptr(cb_mixed);
            for (uint32_t i = 0; i < tpc; ++i) {
                noc_async_write_page(first_x + i, x, x_l1 + i * x_bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(cb_mixed, tpc);
        } else {
            // Bounds: slots (stream - 1) * tpc .. stream * tpc - 1 of the owner's cb_sgather ((streams - 1) * tpc).
            ASSERT(stream >= 1 && stream < streams);
            const uint32_t g_bytes = get_tile_size(cb_gated);
            cb_wait_front(cb_gated, tpc);
            noc_async_write(
                get_read_ptr(cb_gated),
                get_noc_addr(owner_x, owner_y, get_write_ptr(cb_sgather) + (stream - 1) * tpc * g_bytes),
                tpc * g_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(owner_x, owner_y, get_semaphore(sem_s)), 1);
            cb_pop_front(cb_gated, tpc);
            noc_async_atomic_barrier();
        }
    }
}
