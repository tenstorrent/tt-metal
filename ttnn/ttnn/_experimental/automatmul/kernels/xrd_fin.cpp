// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// X4 decoupled reduce-scatter finisher, writer (xrd_common.h, stages [K0, K1) = [3, 4)): each summed pair of cb_o to
// its output pages (one 4 KB DRAM write: a bank pair). The finishers take the last stage off the fabric workers, so a
// worker runs 3 stages, not 4, and the last stage overlaps the workers' stage 2 (its input arrives during it).
// Runtime args: 0 (unused), 1 output address.
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#define XRD_DATAFLOW
#include "xrd_common.h"

using namespace xrd;

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    uint64_t ob[8];
    for (uint32_t b = 0; b < 8; ++b) {
        ob[b] = get_noc_addr_from_bank_id<true>(b, o_addr, noc_index);
    }
    const uint32_t obase = get_read_ptr(CB_O);  // fresh program: the CB's base
    uint32_t j = 0;
    for (uint32_t k = K0; k < K1; ++k) {
        Cur cur;
        cur.set();
        for (uint32_t i = 0; i < N; i += B, j += B) {
            cb_wait_front(CB_O, 2 * B);
            if (i == 0) {
                DeviceTimestampedData("XD_ST", k);
            }
            uint32_t src = obase + (j % NSO) * PKT;
            for (uint32_t b = 0; b < B; ++b, src += PKT) {
                const uint32_t q = RS_OFF + cur.pg();
                noc_async_write(src, ob[q & 7] + (q >> 3) * TB, PKT);
                cur.adv();
            }
            noc_async_writes_flushed();
            cb_pop_front(CB_O, 2 * B);
        }
    }
    DeviceTimestampedData("XD_SENT", j);
    noc_async_write_barrier();
}
