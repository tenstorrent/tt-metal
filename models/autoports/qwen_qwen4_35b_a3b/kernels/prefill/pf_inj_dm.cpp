// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill inject (pf_inj.hpp): data movement. -DPFI_READER: y / r tiles + gate broadcast tiles; otherwise the writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_inj.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfin;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * TB);
}
}  // namespace

void kernel_main() {
    const uint32_t y = pfca::arg(0);
    const uint32_t c = pfca::arg(1);
    uint32_t r[4];
    for (uint32_t b = 0; b < 4; b++) {
        r[b] = pfca::arg(2 + b);
    }
    const uint32_t u0 = pfca::u0(6);
    const uint32_t nu = pfca::n(6);
    for (uint32_t u = u0; u < u0 + nu; u++) {
        const uint32_t i = u / (NT / CG), n0 = (u % (NT / CG)) * CG;
#if defined(PFI_READER)
        // gate broadcast tiles: tile b row k = c[k, b] in all 32 columns (fp32 tile: faces 16x16, row k of face f)
        cb_reserve_back(CB_C, 4);
        const uint32_t lc = get_write_ptr(CB_C);
        const uint32_t st = get_write_ptr(CB_CT);
        noc_async_read(page(c, i), st, TB);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* cs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(st);
        for (uint32_t b = 0; b < 4; b++) {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lc + b * TB);
            for (uint32_t k = 0; k < 32; k++) {
                const uint32_t v = cs[(k / 16) * 512 + (k % 16) * 16 + b];  // column b < 16: face 0 / 2
                volatile tt_l1_ptr uint32_t* f = t + (k / 16) * 512 + (k % 16) * 16;
                for (uint32_t x = 0; x < 16; x++) {
                    f[x] = v;
                    f[256 + x] = v;
                }
            }
        }
        cb_push_back(CB_C, 4);
        for (uint32_t n = n0; n < n0 + CG; n++) {
            cb_reserve_back(CB_Y, 1);
            noc_async_read(page(y, i * NT + n), get_write_ptr(CB_Y), TB);
            cb_reserve_back(CB_R, 4);
            const uint32_t lr = get_write_ptr(CB_R);
            for (uint32_t b = 0; b < 4; b++) {
                noc_async_read(page(r[b], i * NT + n), lr + b * TB, TB);
            }
            noc_async_read_barrier();
            cb_push_back(CB_Y, 1);
            cb_push_back(CB_R, 4);
        }
#else
        for (uint32_t n = n0; n < n0 + CG; n++) {
            for (uint32_t b = 0; b < 4; b++) {
                cb_wait_front(CB_O, 1);
                noc_async_write(get_read_ptr(CB_O), page(r[b], i * NT + n), TB);
                noc_async_writes_flushed();
                cb_pop_front(CB_O, 1);
            }
        }
#endif
    }
#if !defined(PFI_READER)
    noc_async_write_barrier();
#endif
}
