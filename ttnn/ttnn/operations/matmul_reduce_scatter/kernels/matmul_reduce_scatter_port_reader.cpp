// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, NoC0) of port (direction d, link l), on the transport strip.
//
// The port serves the grid rows r with r % num_links == l. For every non-final unit of direction d, in transport
// order, and for each of its rows: wait until the matmul core that computed it announced the pass (mailbox word
// >= pass + 1), then read that core's stage slot (rt x ct bf16 tiles) into cb_port_stage. One push per unit, so the
// sender sees the unit's rows as one batch. At the end the mailbox is zeroed for the next call (every word has
// reached its final value: no core writes it again in this call).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
// Stage zones are permanent; the host compiles them in (MRS_STAGE_ZONES) only for a per-stage breakdown run
// (TT_MRS_STAGE_ZONES=1): the whole-op perf protocol traces 600 programs per profiler read, which leaves ~2 zones per
// RISC per program in the device profiler's DRAM buffer.
#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

void kernel_main() {
    constexpr uint32_t cb_port_stage = get_compile_time_arg_val(0);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t slot_bytes = slot_tiles * tile_bytes;

    uint32_t arg = 0;
    const uint32_t stage_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mailbox_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t gc = get_arg_val<uint32_t>(arg++);        // grid columns of the matmul region
    const uint32_t n_rows = get_arg_val<uint32_t>(arg++);    // grid rows this link serves
    const uint32_t rows_idx = arg;                            // per row: NoC y | rt << 16
    arg += n_rows;
    const uint32_t xs_idx = arg;                              // per grid column: NoC x
    arg += gc;
    const uint32_t n_units = get_arg_val<uint32_t>(arg++);
    const uint32_t units_idx = arg;                           // per unit: src column | src slot << 8 | ct << 16

    volatile tt_l1_ptr uint32_t* mailbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(mailbox_addr);
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t word = get_arg_val<uint32_t>(units_idx + u);
        const uint32_t g = word & 0xFF;
        const uint32_t slot = (word >> 8) & 0xFF;
        const uint32_t ct = word >> 16;
        const uint32_t x = get_arg_val<uint32_t>(xs_idx + g);
        cb_reserve_back(cb_port_stage, n_rows * slot_tiles);
        uint32_t dst = get_write_ptr(cb_port_stage);
        {
            MaybeDeviceZoneScope("port_mailbox_wait");
            for (uint32_t k = 0; k < n_rows; ++k) {
                noc_semaphore_wait_min(mailbox + k * gc + g, slot + 1);
            }
        }
        {
            MaybeDeviceZoneScope("port_gather");
            for (uint32_t k = 0; k < n_rows; ++k) {
                const uint32_t row = get_arg_val<uint32_t>(rows_idx + k);
                noc_async_read(
                    get_noc_addr(x, row & 0xFFFF, stage_addr + slot * slot_bytes), dst, (row >> 16) * ct * tile_bytes);
                dst += slot_bytes;
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_port_stage, n_rows * slot_tiles);
    }
    for (uint32_t i = 0; i < n_rows * gc; ++i) {
        mailbox[i] = 0;
    }
}
