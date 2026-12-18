// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, compute core's in1 side (NOC0) when weights come from a reader-forwarder (pmm_wread.cpp): per block
// reserve the CB_IN1 slot, credit the reader, wait for the reader's write, push. The activation sender core also stages
// each [MB x BW] activation block in CB_XS for pmm_in0.cpp to multicast.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN1 = 1;
constexpr uint32_t CB_XS = 2;
constexpr uint32_t MB = get_named_compile_time_arg_val("mb");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t SEM_CREDIT = 2;
constexpr uint32_t SEM_WVALID = 3;

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t is_sender = get_arg_val<uint32_t>(0);
    const uint32_t rdx = get_arg_val<uint32_t>(1);
    const uint32_t rdy = get_arg_val<uint32_t>(2);
    const InterleavedAddrGen<true> xg = {.bank_base_address = x_addr, .page_size = 2048};
    const uint64_t credit = get_noc_addr(rdx, rdy, get_semaphore(SEM_CREDIT));
    volatile tt_l1_ptr uint32_t* wvalid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(SEM_WVALID));
    uint32_t g = 0;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
        for (uint32_t kb = 0; kb < NKB; ++kb, ++g) {
            if (is_sender) {
                cb_reserve_back(CB_XS, MB * BW);
                uint32_t dst = get_write_ptr(CB_XS);
                for (uint32_t r = 0; r < MB; ++r) {
                    const uint32_t page0 = (mb * MB + r) * KT + kb * BW;
                    for (uint32_t c = 0; c < BW; ++c) {
                        noc_async_read_tile(page0 + c, xg, dst);
                        dst += 2048;
                    }
                }
                noc_async_read_barrier();
                cb_push_back(CB_XS, MB * BW);
            }
            cb_reserve_back(CB_IN1, BW * PN);
            noc_semaphore_inc(credit, 1);
            noc_semaphore_wait_min(wvalid, g + 1);
            cb_push_back(CB_IN1, BW * PN);
        }
    }
    noc_async_atomic_barrier();
}
