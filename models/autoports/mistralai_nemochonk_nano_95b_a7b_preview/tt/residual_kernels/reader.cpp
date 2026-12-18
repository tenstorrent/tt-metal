// SPDX-License-Identifier: Apache-2.0
// Fused wide residual (resid_common.h): reader. Common args: R, NG, X0, X1, X2, u, gamma0, gamma1 (DRAM
// addresses). Per-core args: k (bank / column class), m (group).
#include "api/dataflow/dataflow_api.h"
#include "resid_common.h"

using namespace rk;

void kernel_main() {
    const uint32_t R = get_common_arg_val<uint32_t>(0);
    const uint32_t NG = get_common_arg_val<uint32_t>(1);
    const uint32_t ax[3] = {get_common_arg_val<uint32_t>(2), get_common_arg_val<uint32_t>(3),
                            get_common_arg_val<uint32_t>(4)};
    const uint32_t au = get_common_arg_val<uint32_t>(5);
    const uint32_t ag[2] = {get_common_arg_val<uint32_t>(6), get_common_arg_val<uint32_t>(7)};
    const uint32_t k = get_arg_val<uint32_t>(0);
    const uint32_t m = get_arg_val<uint32_t>(1);

    // every page this core touches is in bank k: page p = r * WT + k + G c sits at offset (p / G) * page_bytes
    if constexpr (NR > 0) {
        cb_reserve_back(CB_J, 1);
        volatile tt_l1_ptr uint32_t* j = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_J));
        for (uint32_t i = 0; i < 1024; ++i) {
            j[i] = 0x3F800000u;
        }
        cb_push_back(CB_J, 1);
        cb_reserve_back(CB_G, NR * NCOL);
        uint32_t dst = get_write_ptr(CB_G);
        for (uint32_t q = 0; q < NR; ++q) {
            for (uint32_t c = 0; c < NCOL; ++c) {  // gamma page j = k + G c -> offset c
                noc_async_read(get_noc_addr_from_bank_id<true>(k, ag[q] + c * FB), dst, FB);
                dst += FB;
            }
        }
        noc_async_read_barrier();
        cb_push_back(CB_G, NR * NCOL);
    }
    for (uint32_t r = m; r < R; r += NG) {
        const uint32_t base = r * NCOL;  // (r * WT + k) / G
        for (uint32_t ch = 0; ch < NCH; ++ch) {
            cb_reserve_back(CB_X, 3 * B);
            uint32_t dx = get_write_ptr(CB_X);
            uint32_t du = 0;
            if constexpr (WR) {
                cb_reserve_back(CB_U, B);
                du = get_write_ptr(CB_U);
            }
            for (uint32_t b = 0; b < B; ++b) {
                const uint32_t o = base + ch * B + b;
                for (uint32_t s = 0; s < 3; ++s) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(k, ax[s] + o * FB), dx, FB);
                    dx += FB;
                }
                if constexpr (WR) {
                    noc_async_read(get_noc_addr_from_bank_id<true>(k, au + o * UB), du, UB);
                    du += UB;
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, 3 * B);
            if constexpr (WR) {
                cb_push_back(CB_U, B);
            }
        }
    }
}
