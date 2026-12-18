// SPDX-License-Identifier: Apache-2.0
// Prefill row-local RMSNorm, reader (see pf_norm_common.hpp). Per unit (tile row r, the core's K parts): the K * T
// tiles of a, then per part the T tiles of x (residual mode) and of gamma (if any).
#include "api/dataflow/dataflow_api.h"
#include "pf_norm_common.hpp"

using namespace pfn;

constexpr uint32_t MODE = get_named_compile_time_arg_val("mode");  // 0 plain, 1 residual
constexpr uint32_t A_TB = get_named_compile_time_arg_val("a_tb");
constexpr uint32_t HAS_G = get_named_compile_time_arg_val("has_g");
constexpr uint32_t T = get_named_compile_time_arg_val("t");
constexpr uint32_t K = get_named_compile_time_arg_val("k");
constexpr uint32_t WT = get_named_compile_time_arg_val("wt");
constexpr uint32_t FPU = get_named_compile_time_arg_val("fpu");
constexpr uint32_t NT = K * T;

void kernel_main() {
    const uint32_t a_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t n_units = get_arg_val<uint32_t>(0);
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t rstride = get_arg_val<uint32_t>(2);
    const uint32_t c = get_arg_val<uint32_t>(3);

    cb_reserve_back(CB_ONES, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(CB_ONES));
        for (uint32_t i = 0; i < BTB / 4; ++i) {
            p[i] = 0x3F803F80u;  // two bf16 ones
        }
    }
    cb_push_back(CB_ONES, 1);
    if constexpr (FPU) {
        cb_reserve_back(CB_EYE, 1);
        volatile tt_l1_ptr uint16_t* p = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(CB_EYE));
        for (uint32_t i = 0; i < BTB / 2; ++i) {
            p[i] = 0;
        }
        // identity: element (r, r) of the 32 x 32 tile; faces 0 (rows/cols 0-15) and 3 (rows/cols 16-31), row-major
        for (uint32_t r = 0; r < 16; ++r) {
            p[r * 16 + r] = 0x3F80;
            p[3 * 256 + r * 16 + r] = 0x3F80;
        }
        cb_push_back(CB_EYE, 1);
    }

    const InterleavedAddrGen<true> ag{.bank_base_address = a_addr, .page_size = A_TB};
    const InterleavedAddrGen<true> xg{.bank_base_address = x_addr, .page_size = FTB};
    const InterleavedAddrGen<true> gg{.bank_base_address = g_addr, .page_size = BTB};
    const uint32_t t0 = c * NT;
    for (uint32_t u = 0; u < n_units; ++u) {
        const uint32_t base = (r0 + u * rstride) * WT + t0;
        for (uint32_t j = 0; j < K; ++j) {
            cb_reserve_back(CB_A, T);
            const uint32_t l1 = get_write_ptr(CB_A);
            for (uint32_t t = 0; t < T; ++t) {
                noc_async_read(ag.get_noc_addr(base + j * T + t), l1 + t * A_TB, A_TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_A, T);
        }
        for (uint32_t j = 0; j < K; ++j) {
            if constexpr (MODE == 1) {
                cb_reserve_back(CB_X, T);
                const uint32_t l1 = get_write_ptr(CB_X);
                for (uint32_t t = 0; t < T; ++t) {
                    noc_async_read(xg.get_noc_addr(base + j * T + t), l1 + t * FTB, FTB);
                }
            }
            if constexpr (HAS_G) {
                cb_reserve_back(CB_G, T);
                const uint32_t l1 = get_write_ptr(CB_G);
                for (uint32_t t = 0; t < T; ++t) {
                    noc_async_read(gg.get_noc_addr(t0 + j * T + t), l1 + t * BTB, BTB);
                }
            }
            noc_async_read_barrier();
            if constexpr (MODE == 1) {
                cb_push_back(CB_X, T);
            }
            if constexpr (HAS_G) {
                cb_push_back(CB_G, T);
            }
        }
    }
}
