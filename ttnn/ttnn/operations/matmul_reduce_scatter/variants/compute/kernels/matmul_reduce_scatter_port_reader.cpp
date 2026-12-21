// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, NoC0) of port (direction d, link l).
//
// The port forwards, in entry order, every (entry, half) whose piece this chip sends in direction d (chain start or
// relay), for the matmul cores of its link. Per item: wait the half's handoff counter (one increment per core and
// item), then per core NoC-read its P-tile finished slot (slot = entry mod handoff depth; cb_finished sits at the same
// L1 address on every core) into cb_port_chunks and, once the read barrier returned, increment that core's consumed
// counter of direction d.
//
// Raw-API note: a pull with per-producer acks (as the ttnn op's port reader); no helper expresses it.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

void kernel_main() {
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t handoff_depth = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t port_depth = get_compile_time_arg_val(7);  // core chunks in cb_port_chunks
    constexpr uint32_t batch = port_depth / 2 > 0 ? port_depth / 2 : 1;

    // runtime: dir, num_items, n_cores half 0, n_cores half 1, items..., cores half 0..., cores half 1...
    const uint32_t dir = get_arg_val<uint32_t>(0);
    const uint32_t num_items = get_arg_val<uint32_t>(1);
    const uint32_t ncores[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    const uint32_t items_idx = 4;
    const uint32_t cores_idx[2] = {items_idx + num_items, items_idx + num_items + ncores[0]};
    if (num_items == 0) {
        return;
    }

    const uint32_t finished_base = get_write_ptr(cb_finished);
    const uint32_t consumed_sem = get_semaphore(dir);  // matmul cores: consumed ack of direction dir
    volatile tt_l1_ptr uint32_t* handoff[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1))};
    uint32_t seen[2] = {0, 0};

    // Gather in batches of `batch` core chunks (one read barrier, one push, then the acks); a batch ends at the next
    // multiple of `batch` chunks in the CB (so a reservation never wraps) and at the end of an item.
    uint32_t pos = 0;  // chunks pushed so far
    uint32_t acks[batch];
    for (uint32_t it = 0; it < num_items; ++it) {
        const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t h = item & 0x1;
        const uint32_t e = (item >> 1) & 0x7FF;
        const uint32_t slot_off = (e % handoff_depth) * slot_bytes;
        seen[h] += ncores[h];
        {
            MaybeDeviceZoneScope("PR-WAIT");
            noc_semaphore_wait_min(handoff[h], seen[h]);
        }
        MaybeDeviceZoneScope("PR-GATHER");
        uint32_t c = 0;
        while (c < ncores[h]) {
            const uint32_t need = batch - pos % batch;
            const uint32_t n = (ncores[h] - c) < need ? (ncores[h] - c) : need;
            cb_reserve_back(cb_port_chunks, n * P);
            const uint32_t wptr = get_write_ptr(cb_port_chunks);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c + i);
                acks[i] = cw;
#if !defined(MRS_ABL_NOXPORT)  // ablation: exchange payload stubbed
                noc_async_read(
                    get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, finished_base + slot_off),
                    wptr + i * slot_bytes,
                    slot_bytes);
#endif
            }
            noc_async_read_barrier();
            cb_push_back(cb_port_chunks, n * P);
            for (uint32_t i = 0; i < n; ++i) {
                noc_semaphore_inc(get_noc_addr(acks[i] & 0xFF, (acks[i] >> 8) & 0xFF, consumed_sem), 1);
            }
            pos += n;
            c += n;
        }
    }
    noc_async_atomic_barrier();
}
