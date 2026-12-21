// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port core reader (NCRISC, NoC0): gathers this port's partial sums from the matmul cores.
//
// The port (direction d, link l) forwards the col-pairs i = d, d + 2, ... of ring steps 0 .. G-2 (East = even q,
// West = odd q, Q even) for the link's R_l grid rows. Col-pair i was computed by grid column g = i % C as its
// (i / C)-th item, so it sits in slot (i / C) % out_slots of each source core's staging buffer. Per col-pair: wait
// until the column's R_l rows have signalled (one program semaphore per grid column, incremented by each source),
// read the R_l items into cb_port_items, then tell each source its slot is free (`consumed`).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

// Stage zones: compiled in only for a per-stage breakdown (host define MRS_STAGE_ZONES, env TT_MRS_STAGE_ZONES=1).
// Always on, the per-round zones overflow the device profiler's buffer under eval/ccl_perf.py's 600-call protocol.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_STAGE_ZONES)
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

void kernel_main() {
    constexpr uint32_t cb_port_items = get_compile_time_arg_val(0);
    constexpr uint32_t item_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t Q = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t R_l = get_compile_time_arg_val(6);  // grid rows per link
    constexpr uint32_t out_slots = get_compile_time_arg_val(7);
    constexpr uint32_t sem_port_col0 = get_compile_time_arg_val(8);
    constexpr uint32_t sem_consumed = get_compile_time_arg_val(9);
    constexpr uint32_t item_bytes = item_tiles * tile_bytes;
    constexpr uint32_t group_tiles = R_l * item_tiles;

    size_t ai = 0;
    const uint32_t d = get_arg_val<uint32_t>(ai++);
    const uint32_t staging_addr = get_arg_val<uint32_t>(ai++);  // cb_partial_out base on every matmul core
    uint32_t xs[C], ys[R_l];
    for (uint32_t k = 0; k < C; ++k) {
        xs[k] = get_arg_val<uint32_t>(ai++);
    }
    for (uint32_t k = 0; k < R_l; ++k) {
        ys[k] = get_arg_val<uint32_t>(ai++);
    }

    uint32_t taken[C];
    for (uint32_t k = 0; k < C; ++k) {
        taken[k] = 0;
    }
    const uint32_t consumed_addr = get_semaphore(sem_consumed);
    for (uint32_t i = d; i < (G - 1) * Q; i += 2) {
        const uint32_t g = i % C;
        const uint32_t slot = (i / C) % out_slots;
        const uint32_t need = R_l * ++taken[g];
        {
            MaybeDeviceZoneScope("port_wait");
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_port_col0 + g)), need);
        }
        MaybeDeviceZoneScope("port_gather");
        cb_reserve_back(cb_port_items, group_tiles);
        const uint32_t wp = get_write_ptr(cb_port_items);
#ifndef MRS_ABL_GATHER
        for (uint32_t rr = 0; rr < R_l; ++rr) {
            noc_async_read(get_noc_addr(xs[g], ys[rr], staging_addr + slot * item_bytes), wp + rr * item_bytes, item_bytes);
        }
        noc_async_read_barrier();
#endif
        for (uint32_t rr = 0; rr < R_l; ++rr) {
            noc_semaphore_inc(get_noc_addr(xs[g], ys[rr], consumed_addr), 1);
        }
        cb_push_back(cb_port_items, group_tiles);
    }
    noc_async_atomic_barrier();
}
