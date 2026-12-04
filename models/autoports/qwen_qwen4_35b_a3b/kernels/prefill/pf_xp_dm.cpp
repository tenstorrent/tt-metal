// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts (pf_xp.hpp): data movement. -DPFXP_READER: X + GU + D weight reads; otherwise the Y writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_xp.hpp"

using namespace pfxp;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t pg_bytes, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * pg_bytes);
}
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t w_base = get_arg_val<uint32_t>(1);
    const uint32_t y_addr = get_arg_val<uint32_t>(2);
    const uint32_t n_items = get_arg_val<uint32_t>(3);
    for (uint32_t it = 0; it < n_items; it++) {
        const uint32_t slot = get_arg_val<uint32_t>(ARG_ITEMS + 3 * it);
        const uint32_t rt0 = get_arg_val<uint32_t>(ARG_ITEMS + 3 * it + 1);
        const uint32_t mb = get_arg_val<uint32_t>(ARG_ITEMS + 3 * it + 2);
#if defined(PFXP_READER)
        const uint32_t eb = w_base + slot * 96 * W_TB;  // this expert's block in every bank
        for (uint32_t kb = 0; kb < KB; kb++) {
            cb_reserve_back(CB_X, MB * KBT);
            uint32_t d = get_write_ptr(CB_X);
            for (uint32_t r = 0; r < mb; r++) {
                for (uint32_t k = 0; k < KBT; k++) {
                    noc_async_read(page(x_addr, X_TB, (rt0 + r) * KT + kb * KBT + k), d, X_TB);
                    d += X_TB;
                }
            }
            cb_reserve_back(CB_W, 64);
            uint32_t w = get_write_ptr(CB_W);
            const uint32_t h = kb / 4, kl = (kb % 4) * KBT;
            for (uint32_t n = 0; n < 8; n++) {  // gate 0-3, up 0-3: 8 contiguous K tiles each
                const uint32_t bank = (n % 4) + 4 * h;
                const uint32_t t0 = (n < 4 ? 0 : 32) + kl;
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, eb + t0 * W_TB), w + n * KBT * W_TB, KBT * W_TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_X, MB * KBT);
            cb_push_back(CB_W, 64);
        }
        for (uint32_t g = 0; g < 16; g++) {
            const uint32_t bank = g / 2, nh = g % 2;
            cb_reserve_back(CB_DW, 16);
            noc_async_read(
                get_noc_addr_from_bank_id<true>(bank, eb + (64 + nh * 16) * W_TB), get_write_ptr(CB_DW), 16 * W_TB);
            noc_async_read_barrier();
            cb_push_back(CB_DW, 16);
        }
#else
        for (uint32_t g = 0; g < 16; g++) {
            const uint32_t c0 = (g / 2) * 8 + (g % 2) * 4;
            for (uint32_t r = 0; r < mb; r++) {
                cb_wait_front(CB_OUT, 4);
                uint32_t s = get_read_ptr(CB_OUT);
                for (uint32_t n = 0; n < 4; n++) {
                    noc_async_write(s + n * Y_TB, page(y_addr, Y_TB, (rt0 + r) * NT + c0 + n), Y_TB);
                }
                noc_async_writes_flushed();
                cb_pop_front(CB_OUT, 4);
            }
        }
#endif
    }
#if !defined(PFXP_READER)
    noc_async_write_barrier();
#endif
}
