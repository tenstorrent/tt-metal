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
    const uint32_t stg_bytes = NSTU * UB;
    const uint32_t stg_end = get_read_ptr(CB_STG) + stg_bytes;
    volatile tt_l1_ptr uint32_t* credit = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_CREDIT));
    const uint32_t wvalid_addr = get_semaphore(SEM_WVALID);
    constexpr uint32_t G = NMB * (NKB / F);
    // Each unit is written under its own transaction id; the previous unit's acks are awaited (and its receiver
    // signalled, its staging slot freed) only after the next unit's write is issued, so one unit is always in flight.
    uint32_t prev_i = 0, prev_t = 0;
    bool have_prev = false;
    uint32_t t = 1;
    auto retire = [&]() {
#ifdef PMM_FWD_NOTRID
        noc_async_write_barrier();
#else
        noc_async_write_barrier_with_trid(prev_t);
#endif
        noc_semaphore_inc(get_noc_addr(rx[prev_i], ry[prev_i], wvalid_addr), 1);
        cb_pop_front(CB_STG, UT);
    };
    for (uint32_t g = 0; g < G; ++g) {
        // receivers credit a group ahead (pmm_wrecv.cpp); should one not have yet, signal the unit in flight first
        if (have_prev && *credit < nrecv * (g + 1)) {
            retire();
            have_prev = false;
        }
        noc_semaphore_wait_min(credit, nrecv * (g + 1));
        const uint32_t dst = in1_base + (g % S) * UB;
        for (uint32_t i = 0; i < nrecv; ++i) {
            // this unit sits behind the one still in flight
            cb_wait_front(CB_STG, have_prev ? 2 * UT : UT);
            uint32_t src = get_read_ptr(CB_STG) + (have_prev ? UB : 0);
            if (src >= stg_end) {
                src -= stg_bytes;
            }
#ifndef PMM_ABLATE_FWD
            const uint64_t d = get_noc_addr(rx[i], ry[i], dst);
            for (uint32_t off = 0; off < UB; off += NOC_MAX_BURST_SIZE) {
                const uint32_t n = UB - off < NOC_MAX_BURST_SIZE ? UB - off : NOC_MAX_BURST_SIZE;
#ifdef PMM_FWD_NOTRID
                noc_async_write(src + off, d + off, n);
#else
                noc_async_write_one_packet_with_trid(src + off, d + off, n, t);
#endif
            }
#endif
            if (have_prev) {
                retire();
            }
            prev_i = i;
            prev_t = t;
            have_prev = true;
#ifdef PMM_FWD_SERIAL
            retire();
            have_prev = false;
#endif
            t = t == 15 ? 1 : t + 1;
        }
    }
    if (have_prev) {
        retire();
    }
    noc_async_atomic_barrier();
}
