// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, weight forwarder (reader cores, BRISC, NOC1): for each group g, once every receiver has reserved
// CB_IN1 space for it (credit semaphore), writes each staged unit (pmm_wread.cpp) to its receiver's CB_IN1 slot
// g % S (CB_IN1 sits at the same address on every core) and increments the receiver's valid semaphore.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN1 = 1;
constexpr uint32_t CB_STG = 6;
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t F = get_named_compile_time_arg_val("f");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t WTB = get_named_compile_time_arg_val("w_tile_bytes");
constexpr uint32_t S = get_named_compile_time_arg_val("in1_slots");  // CB_IN1 slots of one unit
constexpr uint32_t MAXR = get_named_compile_time_arg_val("max_recv");
constexpr uint32_t UT = F * BW * PN;
constexpr uint32_t UB = UT * WTB;
constexpr uint32_t NSTU = get_named_compile_time_arg_val("stage_units");
constexpr uint32_t SEM_CREDIT = 2;
constexpr uint32_t SEM_WVALID = 3;

void kernel_main() {
    uint32_t a = 0;
    a += 2;  // bank, j0 (reader's)
    const uint32_t nrecv = get_arg_val<uint32_t>(a++);
    uint32_t rx[MAXR], ry[MAXR];
    for (uint32_t i = 0; i < nrecv; ++i) {
        rx[i] = get_arg_val<uint32_t>(a++);
        ry[i] = get_arg_val<uint32_t>(a++);
        a++;
    }
    if (nrecv == 0) {
        return;
    }
    const uint32_t in1_base = get_write_ptr(CB_IN1);
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_CREDIT));
    const uint32_t wvalid_addr = get_semaphore(SEM_WVALID);
    constexpr uint32_t G = NMB * (NKB / F);
    // A unit's receiver is signalled once its writes have left this core (flushed), not once they are acked: the
    // increment follows the data on the same unicast path, so it lands after it, and the next unit's writes start
    // without the ack round trip. (Writes under transaction ids with per-id barriers hung on this NOC.)
    for (uint32_t g = 0; g < G; ++g) {
        noc_semaphore_wait_min(credit, nrecv * (g + 1));
        const uint32_t dst = in1_base + (g % S) * UB;
        for (uint32_t i = 0; i < nrecv; ++i) {
            cb_wait_front(CB_STG, UT);
            const uint32_t src = get_read_ptr(CB_STG);
            const uint64_t d = get_noc_addr(rx[i], ry[i], dst);
#ifndef PMM_ABLATE_FWD
            for (uint32_t off = 0; off < UB; off += NOC_MAX_BURST_SIZE) {
                const uint32_t n = UB - off < NOC_MAX_BURST_SIZE ? UB - off : NOC_MAX_BURST_SIZE;
                noc_async_write(src + off, d + off, n);
            }
#endif
#ifdef PMM_FWD_ACKED
            noc_async_write_barrier();
#else
            noc_async_writes_flushed();
#endif
            noc_semaphore_inc(get_noc_addr(rx[i], ry[i], wvalid_addr), 1);
            cb_pop_front(CB_STG, UT);
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
