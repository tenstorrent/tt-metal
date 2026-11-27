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
// Named compile-time args: tpc, cps, ndi, cb_part, cb_gather, cb_r, cb_rin, cb_out, cb_dpart, cb_dgather, sem_gather,
// sem_r, sem_d, fuse_write, cb_hout. Compile-time args: TensorAccessorArgs of the output, then of h' (without
// fuse_write a placeholder, never written), from 0.
// Runtime args: 0 output addr, 1 first tile, 2-3 stream reducer NoC x, y, 4 slot, 5 is reducer, 6 slot in the group's
// di reducers, 7.. the NoC x, y of the group's ndi di reducers, then (stream reducer only) the NoC x, y of each of the
// cps workers of the stream, then (fuse_write) the h' addr.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"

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
    constexpr bool fuse_write = get_named_compile_time_arg_val("fuse_write") != 0;
    constexpr uint32_t cb_hout = get_named_compile_time_arg_val("cb_hout");

    if constexpr (fuse_write) {
        const uint32_t hout_arg = stream_xy + (is_reducer ? 2 * cps : 0);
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

    if (is_reducer) {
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

    const uint32_t out_bytes = get_tile_size(cb_out);
    cb_wait_front(cb_out, tpc);
    const uint32_t out_l1 = get_read_ptr(cb_out);
    for (uint32_t i = 0; i < tpc; ++i) {
        noc_async_write_page(first + i, out, out_l1 + i * out_bytes);
    }
    noc_async_write_barrier();
    cb_pop_front(cb_out, tpc);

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
}
