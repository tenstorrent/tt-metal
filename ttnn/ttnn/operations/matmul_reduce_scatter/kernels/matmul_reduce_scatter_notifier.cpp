// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter arrival notifier (BRISC, NoC1), one per incoming (direction, link), on an idle core of the last
// grid column. The neighbour's port sends a step's runs as plain fabric writes, then one flushed header-only atomic
// increment of this core's counter (a global semaphore). The receiving router issues a flushed increment only after
// every earlier write it delivered has been acknowledged (router_local_delivery.hpp local_atomic_inc ->
// flush_write_to_noc_pipeline), and one connection's packets are delivered in order, so a count of k means steps
// 0 .. k-1 have landed. Fan each step out to the arrival counter of every matmul core of the link's grid rows, one
// posted atomic per core on NoC1 (Perf 1: a NoC0 multicast fan-out competed with the W column multicasts and made
// the op ~20 us slower). Re-arm by subtracting what was consumed.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_schedule.hpp"

void kernel_main() {
    constexpr uint32_t G = get_compile_time_arg_val(0);
    constexpr uint32_t WN = get_compile_time_arg_val(1);
    constexpr uint32_t ROWS = get_compile_time_arg_val(2);

    size_t a = 0;
    const uint32_t y0 = get_arg_val<uint32_t>(a++);
    const uint32_t y1 = get_arg_val<uint32_t>(a++);
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // the matmul cores' counter for this direction
    const uint32_t notify_addr = get_arg_val<uint32_t>(a++);   // my counter
    uint32_t vy[ROWS];
    for (uint32_t i = 0; i < ROWS; ++i) {
        vy[i] = get_arg_val<uint32_t>(a++);
    }
    uint32_t vx[WN];
    for (uint32_t i = 0; i < WN; ++i) {
        vx[i] = get_arg_val<uint32_t>(a++);
    }

    volatile tt_l1_ptr uint32_t* ntf = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(notify_addr);
    uint32_t k = 0;
    for (uint32_t t = 0; t + 1 < G; ++t) {
        {
            MaybeDeviceZoneScope("NT-WAIT");
            noc_semaphore_wait_min(ntf, ++k);
        }
        for (uint32_t y = y0; y < y1; ++y) {
            for (uint32_t x = 0; x < WN; ++x) {
                noc_semaphore_inc<true>(get_noc_addr(vx[x], vy[y], arrival_addr), 1);
            }
        }
    }
    noc_semaphore_inc(get_noc_addr(notify_addr), 0u - k);
    noc_async_atomic_barrier();
}
