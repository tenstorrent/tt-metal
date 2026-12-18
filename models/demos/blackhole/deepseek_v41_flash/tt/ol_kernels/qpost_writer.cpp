// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// otherlayers: writer of the indexer-q RoPE program: one output tile per core to page t of the [R,1,32,128] bf16 TILE
// tensor (DRAM or L1 interleaved).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "ol_zones.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
#ifdef KFA_P4
    // DSV41_KF_ATTN_P4 (tt/kf_attn_p4.py qpost_fp4): the tile goes into cb_x4 of fp4 core NT + t / NBLK (slot t % NBLK)
    // of the same program instead of to DRAM / L1, then that core's semaphore counts it. cb_x4 and the semaphore live
    // on both core sets, so their local L1 addresses are the remote ones. Common args: [0, gx, xmap[gx], ymap[gy]]
    // (NOC x of logical column x, NOC y of logical row y).
    constexpr uint32_t cb_x4 = get_compile_time_arg_val(1);
    constexpr uint32_t sem_id = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t NBLK = get_compile_time_arg_val(4);
    const uint32_t gx = get_common_arg_val<uint32_t>(1);
    const uint32_t t = ol_core_idx(gx);
    const uint32_t b = NT + t / NBLK;
    const uint32_t nx = get_common_arg_val<uint32_t>(2 + b % gx);
    const uint32_t ny = get_common_arg_val<uint32_t>(2 + gx + b / gx);
    OLZ("Z_WALL");
    cb_wait_front(cb_out, 1);
    noc_async_write(get_read_ptr(cb_out), get_noc_addr(nx, ny, get_write_ptr(cb_x4) + (t % NBLK) * 2048), 2048);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(nx, ny, get_semaphore(sem_id)), 1);
    noc_async_atomic_barrier();
    cb_pop_front(cb_out, 1);
#else
    constexpr auto o_args = TensorAccessorArgs<1>();
    const uint32_t t = ol_core_idx(get_common_arg_val<uint32_t>(1));
    const uint32_t o_addr = get_common_arg_val<uint32_t>(0);
    OLZ("Z_WALL");
    Noc noc;
    const auto o_acc = TensorAccessor(o_args, o_addr, 2048);
    experimental::CB out(cb_out);
    out.wait_front(1);
    noc.async_write(out, o_acc, 2048, {.offset_bytes = 0}, {.page_id = t, .offset_bytes = 0});
    noc.async_write_barrier();
    out.pop_front(1);
#endif
}
