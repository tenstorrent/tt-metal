// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// qk_heads writer of the RoPE cores (n = 14, 15): the rotated tiles -> out pages t*16+n.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>
#ifdef QKH_S2SIG
#include "internal/firmware_common.h"
#endif

void kernel_main() {
    constexpr uint32_t cb_o = get_compile_time_arg_val(0);
    constexpr auto o_args = TensorAccessorArgs<1>();
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t t0 = get_arg_val<uint32_t>(1);
    const uint32_t nt = get_arg_val<uint32_t>(2);
    Noc noc;
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(2), 2048);
    experimental::CB out(cb_o);
    for (uint32_t i = 0; i < nt; ++i) {
        out.wait_front(i + 1);
        noc.async_write(
            out, o_acc, 2048, {.offset_bytes = i * 2048}, {.page_id = (t0 + i) * 16 + n, .offset_bytes = 0});
    }
    noc.async_write_barrier();
#ifdef QKH_KVSIG
    // DSV41_QKH_KVFUSE (tt/paged_ops.qkh_kv_step): the tiles are in q_rot; the kv-step core that writes the last ring
    // slice of row t0 + i (runtime args 3 + 2i, 4 + 2i: its NoC x, y) reads columns 14 / 15 once both rope cores have
    // counted
    const uint32_t sem = get_semaphore(0);
    for (uint32_t i = 0; i < nt; ++i) {
        noc_semaphore_inc(get_noc_addr(get_arg_val<uint32_t>(3 + 2 * i), get_arg_val<uint32_t>(4 + 2 * i), sem), 1);
    }
    noc_async_atomic_barrier();
#endif
#ifdef QKH_S2SIG
    // DSV41_KF_ATTN_QKS (tt/kf_attn_qks.py, QKH_S2SIG): column n of the rows t0 .. t0+nt-1 is in q_rot: count it on
    // the QKH_S2_G sparse SDPA cores of each of those rows (row-major layout of width QKH_S2_W from core (0, 0)), which
    // read Q once all 16 columns of their row are counted. The tiles are read back on this NoC first: the write
    // barrier alone does not make DRAM writes visible to the SDPA readers' reads (see paged_kv_step_split.cpp, KVS_S2).
    for (uint32_t i = 0; i < nt; ++i) {
        noc_async_read(o_acc.get_noc_addr((t0 + i) * 16 + n), out.get_read_ptr() + i * 2048, 2048);
    }
    noc_async_read_barrier();
    for (uint32_t i = 0; i < nt; ++i) {
        for (uint32_t g = 0; g < QKH_S2_G; ++g) {
            const uint32_t j = (t0 + i) * QKH_S2_G + g;
            const coord_t c = get_virtual_coord_from_worker_logical_coord(j % QKH_S2_W, j / QKH_S2_W);
            noc_semaphore_inc(get_noc_addr(c.x, c.y, get_semaphore(QKH_S2_SEM)), 1);
        }
    }
    noc_async_atomic_barrier();
#endif
    out.pop_front(nt);
}
