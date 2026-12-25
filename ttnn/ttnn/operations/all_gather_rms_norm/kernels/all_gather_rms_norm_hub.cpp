// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — hub (one fixed core per chip, RISCV_0 / NoC0). Owns the chip's three rendezvous:
//   1. every worker's partials are in S[p] (n_workers increments) -> release the stats ports (link-0 senders);
//   2. every other chip's partials are in S[q] (G - 1 forwards from the link-0 ports) -> multicast the whole stats
//      scratch to the grid (same address everywhere), then set every core's stats-ready semaphore (multicast);
//   3. every worker wrote its normalized tiles (n_workers increments) -> release the port readers (own slice ready).
// The counters are program-local semaphores, reset by dispatch at every launch.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t sem_local_stats = get_compile_time_arg_val(0);
    constexpr uint32_t sem_remote_stats = get_compile_time_arg_val(1);
    constexpr uint32_t sem_done = get_compile_time_arg_val(2);
    constexpr uint32_t sem_stats_ready = get_compile_time_arg_val(3);
    constexpr uint32_t sem_own_stats = get_compile_time_arg_val(4);
    constexpr uint32_t sem_own_ready = get_compile_time_arg_val(5);
    constexpr uint32_t sem_gathered = get_compile_time_arg_val(6);      // ports whose arrivals have all landed
    constexpr uint32_t sem_gather_ready = get_compile_time_arg_val(7);  // every core: re-tile may start

    size_t a = 0;
    const uint32_t n_workers = get_arg_val<uint32_t>(a++);
    const uint32_t n_remote = get_arg_val<uint32_t>(a++);  // G - 1
    const uint32_t scratch = get_arg_val<uint32_t>(a++);
    const uint32_t scratch_bytes = get_arg_val<uint32_t>(a++);
    const uint32_t mc_x0 = get_arg_val<uint32_t>(a++);  // grid rectangle (NoC0 virtual coordinates)
    const uint32_t mc_y0 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_x1 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_y1 = get_arg_val<uint32_t>(a++);
    const uint32_t mc_cores = get_arg_val<uint32_t>(a++);  // cores in the rectangle, including this one
    const uint32_t n_stats_ports = get_arg_val<uint32_t>(a++);
    const uint32_t stats_ports_idx = a;  // x << 16 | y
    a += n_stats_ports;
    const uint32_t n_send_ports = get_arg_val<uint32_t>(a++);
    const uint32_t send_ports_idx = a;
    a += n_send_ports;
    const uint32_t n_gather_ports = get_arg_val<uint32_t>(a++);  // 0 = no re-tile pass (tile-aligned W_local)

    auto sem = [](uint32_t id) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)); };

    {
        MaybeDeviceZoneScope("AGR-HUB-LOCAL");
        noc_semaphore_wait_min(sem(sem_local_stats), n_workers);
        for (uint32_t i = 0; i < n_stats_ports; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(stats_ports_idx + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(sem_own_stats)), 1);
        }
    }
    {
        MaybeDeviceZoneScope("AGR-HUB-REMOTE");
        if (n_remote > 0) {
            noc_semaphore_wait_min(sem(sem_remote_stats), n_remote);
        }
    }
    {
        MaybeDeviceZoneScope("AGR-HUB-MCAST");
        const uint64_t mc_data = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, scratch);
        noc_async_write_multicast_loopback_src(scratch, mc_data, scratch_bytes, mc_cores);
        noc_async_write_barrier();
        volatile tt_l1_ptr uint32_t* ready = sem(sem_stats_ready);
        *ready = 1;
        const uint64_t mc_sem = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(sem_stats_ready));
        noc_semaphore_set_multicast_loopback_src(get_semaphore(sem_stats_ready), mc_sem, mc_cores);
    }
    {
        MaybeDeviceZoneScope("AGR-HUB-DONE");
        noc_semaphore_wait_min(sem(sem_done), n_workers);
        for (uint32_t i = 0; i < n_send_ports; ++i) {
            const uint32_t xy = get_arg_val<uint32_t>(send_ports_idx + i);
            noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(sem_own_ready)), 1);
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
    }
    if (n_gather_ports > 0) {
        // W_local % 32 != 0: once every port has drained its arrivals, the staging buffer holds every slice; release
        // the workers' re-tile pass (multicast set, like stats-ready).
        MaybeDeviceZoneScope("AGR-HUB-GATHER");
        noc_semaphore_wait_min(sem(sem_gathered), n_gather_ports);
        *sem(sem_gather_ready) = 1;
        const uint64_t mc = get_noc_multicast_addr(mc_x0, mc_y0, mc_x1, mc_y1, get_semaphore(sem_gather_ready));
        noc_semaphore_set_multicast_loopback_src(get_semaphore(sem_gather_ready), mc, mc_cores);
        noc_async_write_barrier();
    }
}
