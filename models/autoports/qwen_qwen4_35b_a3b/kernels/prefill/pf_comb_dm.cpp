// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill MoE combine (pf_comb.hpp): data movement. -DPFC_READER: weight (expanded to tiles here) / slab / shared
// reads; otherwise the writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_comb.hpp"

using namespace pfcomb;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * TB);
}
}  // namespace

void kernel_main() {
    const uint32_t ys = get_arg_val<uint32_t>(0);
    const uint32_t wa = get_arg_val<uint32_t>(1);
    const uint32_t ysh = get_arg_val<uint32_t>(2);
    const uint32_t out = get_arg_val<uint32_t>(3);
    const uint32_t spt = get_arg_val<uint32_t>(4);
    const uint32_t u0 = get_arg_val<uint32_t>(5);
    const uint32_t nu = get_arg_val<uint32_t>(6);
    for (uint32_t u = u0; u < u0 + nu; u++) {
        const uint32_t i = u / (NT / CG), n0 = (u % (NT / CG)) * CG;
#if defined(PFC_READER)
        // weight tiles: page (k Spt + i) of w = the 32 tokens' weights of slab k (fp32) -> every column of row t
        cb_reserve_back(CB_W, K);
        const uint32_t wl = get_write_ptr(CB_W);
        for (uint32_t k = 0; k < K; k++) {
            const uint32_t p = k * spt + i;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, wa + (p / NUM_DRAM_BANKS) * 128),
                wl + k * TB + TB - 128,
                128);  // staged at the end of the tile (its rows 30-31 written last)
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < K; k++) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(wl + k * TB);
            uint32_t v[32];
            for (uint32_t r = 0; r < 32; r++) {
                v[r] = t[(TB - 128) / 4 + r];
            }
            for (uint32_t r = 0; r < 32; r++) {
                volatile tt_l1_ptr uint32_t* f = t + ((r / 16) * 2) * 256 + (r % 16) * 16;
                for (uint32_t c = 0; c < 16; c++) {
                    f[c] = v[r];
                    f[256 + c] = v[r];
                }
            }
        }
        cb_push_back(CB_W, K);
        for (uint32_t n = n0; n < n0 + CG; n++) {
            cb_reserve_back(CB_Y, K + 1);
            const uint32_t yl = get_write_ptr(CB_Y);
            noc_async_read(page(ysh, i * NT + n), yl, TB);
            for (uint32_t k = 0; k < K; k++) {
                noc_async_read(page(ys, (k * spt + i) * NT + n), yl + (k + 1) * TB, TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_Y, K + 1);
        }
#else
        for (uint32_t n = n0; n < n0 + CG; n++) {
            cb_wait_front(CB_O, 1);
            noc_async_write(get_read_ptr(CB_O), page(out, i * NT + n), TB);
            noc_async_writes_flushed();
            cb_pop_front(CB_O, 1);
        }
#endif
    }
#if !defined(PFC_READER)
    noc_async_write_barrier();
#endif
}
