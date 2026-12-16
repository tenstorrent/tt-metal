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
// KRN (DESIGN.md 2.41, the collectives fix): AMM_OUT_POSTED (host: always) writes the output pairs posted through
// amm_fence (amm_ow_fence.h) and fences them before the kernel ends.
#ifdef AMM_OUT_POSTED
#include "amm_ow_fence.h"
#endif

using namespace xrd;

void kernel_main() {
    const uint32_t o_addr = get_arg_val<uint32_t>(1);
    uint64_t ob[8];
    for (uint32_t b = 0; b < 8; ++b) {
        ob[b] = get_noc_addr_from_bank_id<true>(b, o_addr, noc_index);
    }
    const uint32_t obase = get_read_ptr(CB_O);  // fresh program: the CB's base
#ifdef AMM_OUT_POSTED
    AmmOwFence amm_fence;
#endif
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
#ifdef AMM_OUT_POSTED
                amm_fence.write(src, ob[q & 7] + (q >> 3) * TB, PKT, q & 7u, NOC_UNICAST_WRITE_VC);
#else
                noc_async_write(src, ob[q & 7] + (q >> 3) * TB, PKT);
#endif
                cur.adv();
            }
#ifdef AMM_OUT_POSTED
            amm_fence.flushed();
#else
            noc_async_writes_flushed();
#endif
            cb_pop_front(CB_O, 2 * B);
        }
    }
    DeviceTimestampedData("XD_SENT", j);
#ifdef AMM_OUT_POSTED
    amm_fence.finish((obase + 63u) & ~63u);  // KRN: every pair popped: cb_o takes the fence reads
#endif
    noc_async_write_barrier();
}
