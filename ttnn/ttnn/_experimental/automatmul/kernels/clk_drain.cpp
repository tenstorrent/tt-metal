// SPDX-License-Identifier: Apache-2.0
// automatmul clock calibration (CAL: amm.calibrate, calibrate.cpp; was _clockcal.py; copy of
// stream/probes/fp/cp_drain.cpp): pops the output of each pass and records the wall clock every `stride` passes (up to
// 500 stamps), then writes [t0 lo, t0 hi, n stamps, cycles t1 - t0, stamps - t0 ...] to row idx of the result buffer
// (2 KB rows, DRAM interleaved) and, if nstop > 0, increments the stop semaphore of nstop streamer cores.
// CAL: the row is written posted and completed by the read-back fence (amm_ow_fence.h: no acked DRAM write, AGENT_RULES
// "Response-VC lock" (b)); the fence's 64 B land in the timestamp CB's second page (the CB is 2 pages).
// rt: 0 active 1 npass 2 out tiles 3 res_addr 4 idx 5 stride 6 nstop 7.. nstop x xy
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "amm_ow_fence.h"

void kernel_main() {
    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ts = get_compile_time_arg_val(1);
    constexpr uint32_t sem_stop = get_compile_time_arg_val(2);
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    const uint32_t npass = get_arg_val<uint32_t>(1), nout = get_arg_val<uint32_t>(2);
    const uint32_t res = get_arg_val<uint32_t>(3), idx = get_arg_val<uint32_t>(4), stride = get_arg_val<uint32_t>(5);
    const uint32_t nstop = get_arg_val<uint32_t>(6);
    volatile tt_l1_ptr uint32_t* ts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ts));
    const uint64_t t0 = get_timestamp();
    uint32_t n = 0;
    for (uint32_t p = 0; p < npass; ++p) {
        cb_wait_front(cb_out, nout);
        cb_pop_front(cb_out, nout);
        if ((p + 1) % stride == 0 && n < 500) {
            ts[4 + n] = (uint32_t)(get_timestamp() - t0);
            ++n;
        }
    }
    const uint64_t t1 = get_timestamp();
    ts[0] = (uint32_t)t0;
    ts[1] = (uint32_t)(t0 >> 32);
    ts[2] = n;
    ts[3] = (uint32_t)(t1 - t0);
    for (uint32_t i = 0; i < nstop; ++i) {
        const uint32_t xy = get_arg_val<uint32_t>(7 + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 0xFFFF, get_semaphore(sem_stop)), 1);
    }
    noc_async_atomic_barrier();
    AmmOwFence fence;
    fence.write(get_write_ptr(cb_ts), get_noc_addr_from_bank_id<true>(idx % 8, res + (idx / 8) * 2048), 2048, idx % 8,
                NOC_UNICAST_WRITE_VC);
    fence.finish(get_write_ptr(cb_ts) + 2048);
}
