// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, compute core's in1 side (NCRISC, NOC0) when weights come from a reader core (pmm_wread.cpp,
// pmm_wfwd.cpp): per group of F K blocks reserve the CB_IN1 space, credit the reader, wait for the forwarder's write,
// push. On an activation sender core it also stages that sender's [MB x BW] activation blocks (block g % NS == my_s)
// in CB_XS for pmm_in0.cpp to multicast.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN1 = 1;
constexpr uint32_t CB_XS = 2;
constexpr uint32_t MB = get_named_compile_time_arg_val("mb");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t F = get_named_compile_time_arg_val("f");  // K blocks per forwarded unit
constexpr uint32_t NS = get_named_compile_time_arg_val("n_senders");
constexpr uint32_t SEM_CREDIT = 2;
constexpr uint32_t SEM_WVALID = 3;
constexpr uint32_t ATB = 2048;

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t my_s = get_arg_val<uint32_t>(0);  // activation sender index, NS if none
    const uint32_t rdx = get_arg_val<uint32_t>(1);
    const uint32_t rdy = get_arg_val<uint32_t>(2);
    const InterleavedAddrGen<true> xg = {.bank_base_address = x_addr, .page_size = ATB};
    const uint64_t credit = get_noc_addr(rdx, rdy, get_semaphore(SEM_CREDIT));
    volatile tt_l1_ptr uint32_t* wvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WVALID));
    constexpr uint32_t UT = F * BW * PN;
    constexpr uint32_t G = NMB * (NKB / F);
    noc_semaphore_inc(credit, 1);  // group 0
    uint32_t g = 0, blk = 0;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
        for (uint32_t gg = 0; gg < NKB / F; ++gg, ++g) {
            for (uint32_t f = 0; f < F; ++f, ++blk) {
                if (blk % NS != my_s) {
                    continue;
                }
                const uint32_t kb = gg * F + f;
                cb_reserve_back(CB_XS, MB * BW);
                uint32_t dst = get_write_ptr(CB_XS);
                for (uint32_t r = 0; r < MB; ++r) {
                    const uint32_t page0 = (mb * MB + r) * KT + kb * BW;
                    for (uint32_t c = 0; c < BW; ++c) {
                        noc_async_read_tile(page0 + c, xg, dst);
                        dst += ATB;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_XS, MB * BW);
            }
            // slots g and g + 1 free (slot of g + 1 last held group g - 2): credit g + 1 before waiting for g, so
            // the forwarder never waits on this core's round trip
#ifdef PMM_RECV_NOAHEAD
            cb_reserve_back(CB_IN1, UT);
            if (g > 0) {
                noc_semaphore_inc(credit, 1);
            }
#else
            cb_reserve_back(CB_IN1, 2 * UT);
            if (g + 1 < G) {
                noc_semaphore_inc(credit, 1);
            }
#endif
            noc_semaphore_wait_min(wvalid, g + 1);
            cb_push_back(CB_IN1, UT);
        }
    }
    noc_async_atomic_barrier();
}
