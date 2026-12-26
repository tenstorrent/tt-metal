// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — hub (RISCV_0, one fixed core, the same logical core on every chip).
//
// Ready fence between calls. Every chip's link-0 port of each direction multicasts one "ready" increment to the hub of
// every chip in that direction at its start. A chip may write into its peers' outputs only once every peer in the
// direction has started this call (so has finished everything before it, including the previous result's consumer).
// The hub waits for the readies from the chips toward which each direction sends, re-arms the counter by what it
// consumed (it is persistent: a global semaphore), and releases that direction's local ports (program semaphore).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

void kernel_main() {
    constexpr uint32_t sem_go = get_compile_time_arg_val(0);
    size_t a = 0;
#ifdef AGRLO_DIAG
    uint32_t go_t[2] = {0, 0};
#endif
    MaybeDeviceZoneScope("AGR-HUB");
    for (uint32_t d = 0; d < 2; ++d) {
        const uint32_t ready_addr = get_arg_val<uint32_t>(a++);
        const uint32_t expect = get_arg_val<uint32_t>(a++);
        const uint32_t n_ports = get_arg_val<uint32_t>(a++);
        if (expect > 0) {
            volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready_addr);
            noc_semaphore_wait_min(ready, expect);
            noc_semaphore_inc(get_noc_addr(ready_addr), 0u - expect);
        }
        for (uint32_t k = 0; k < n_ports; ++k) {
            const uint32_t e = get_arg_val<uint32_t>(a++);
            noc_semaphore_inc(get_noc_addr(e >> 16, e & 0xffff, get_semaphore(sem_go)), 1);
        }
#ifdef AGRLO_DIAG
        go_t[d] = static_cast<uint32_t>(get_timestamp());
#endif
    }
    {
        // landing order: relay the forward-chain leader's per-row head increments (hub scratch words) to this chip's
        // head-gated forward ports, then re-arm (persistent scratch).
        const uint32_t counters = get_arg_val<uint32_t>(a++);
        const uint32_t n_head = get_arg_val<uint32_t>(a++);
        const uint32_t hidx = a;
        a += 3 * n_head;
        uint32_t done = 0;
        uint32_t relayed[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        while (done < n_head) {
            done = 0;
            for (uint32_t i = 0; i < n_head; ++i) {
                const uint32_t word = get_arg_val<uint32_t>(hidx + 3 * i);
                const uint32_t rows = get_arg_val<uint32_t>(hidx + 3 * i + 1);
                const uint32_t xy = get_arg_val<uint32_t>(hidx + 3 * i + 2);
                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + word * 4);
                const uint32_t v = *w;
                if (relayed[i] < v && relayed[i] < rows) {
                    const uint32_t n = (v < rows ? v : rows) - relayed[i];
                    if (xy != 0) {
                        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xffff, counters + 12), n);
                    }
                    relayed[i] += n;
                }
                done += relayed[i] >= rows;
            }
        }
        for (uint32_t i = 0; i < n_head; ++i) {
            const uint32_t word = get_arg_val<uint32_t>(hidx + 3 * i);
            const uint32_t rows = get_arg_val<uint32_t>(hidx + 3 * i + 1);
            noc_semaphore_inc(get_noc_addr(counters + word * 4), 0u - rows);
        }
#ifdef AGRLO_DIAG
        volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters);
        w[1] = go_t[0];
        w[2] = go_t[1];
#endif
    }

    noc_async_atomic_barrier();
}
