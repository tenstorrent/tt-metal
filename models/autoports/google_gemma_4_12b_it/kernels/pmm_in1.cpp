// SPDX-License-Identifier: Apache-2.0
// Prefill matmul, weight reader. The weight [K, N] bfp8 is interleaved with N/32 % 8 == 0, so tile (k, n) lives in
// bank n % 8 at bank-local page k * (Nt / 8) + n / 8: this core's columns n = bank + 8 * (j0 + j), j < nvalid, are one
// contiguous run per k row in one bank. Each K block (BW rows) goes to CB_IN1 as [BW x PN] tiles, k-major, the layout
// the stock matmul compute kernel reads; columns past nvalid are left as they are (their outputs are not written).
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CB_IN1 = 1;
constexpr uint32_t CB_XS = 2;  // sender only: activation staging, multicast from here by pmm_in0.cpp
constexpr uint32_t MB = get_named_compile_time_arg_val("mb");
constexpr uint32_t KT = get_named_compile_time_arg_val("kt");
constexpr uint32_t BW = get_named_compile_time_arg_val("bw");
constexpr uint32_t NKB = get_named_compile_time_arg_val("nkb");
constexpr uint32_t NMB = get_named_compile_time_arg_val("nmb");
constexpr uint32_t PN = get_named_compile_time_arg_val("pn");
constexpr uint32_t PER_BANK = get_named_compile_time_arg_val("per_bank");
constexpr uint32_t WTB = get_named_compile_time_arg_val("w_tile_bytes");

void kernel_main() {
    const uint32_t w_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(0);
    const uint32_t j0 = get_arg_val<uint32_t>(1);
    const uint32_t nvalid = get_arg_val<uint32_t>(2);
    const uint32_t is_sender = get_arg_val<uint32_t>(3);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(1);
    const InterleavedAddrGen<true> xg = {.bank_base_address = x_addr, .page_size = 2048};
    const uint32_t run = nvalid * WTB;
    for (uint32_t mb = 0; mb < NMB; ++mb) {
        for (uint32_t kb = 0; kb < NKB; ++kb) {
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
            uint32_t l1 = get_write_ptr(CB_IN1);
#ifndef PMM_ABLATE_W
            if (run) {
                for (uint32_t kk = 0; kk < BW; ++kk) {
                    const uint32_t k = kb * BW + kk;
                    noc_async_read(get_noc_addr_from_bank_id<true>(bank, w_addr + (k * PER_BANK + j0) * WTB), l1, run);
                    l1 += PN * WTB;
                }
                noc_async_read_barrier();
            }
#endif
            cb_push_back(CB_IN1, BW * PN);
        }
    }
}
