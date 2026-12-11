// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR middle (pf_grm.hpp): data movement. -DPFGM_READER: d tiles; otherwise the h16 / c writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grm.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfgm;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p, uint32_t tb) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * tb);
}
}  // namespace

void kernel_main() {
    const uint32_t d = pfca::arg(0);
    const uint32_t h = pfca::arg(1);
    const uint32_t c = pfca::arg(2);
    const uint32_t u0 = pfca::u0(3);
    const uint32_t nu = pfca::n(3);
    for (uint32_t i = u0; i < u0 + nu; i++) {
#if defined(PFGM_READER)
        cb_reserve_back(CB_D, ND);
        const uint32_t l = get_write_ptr(CB_D);
        for (uint32_t n = 0; n < ND; n++) {
            noc_async_read(page(d, i * ND + n, TB), l + n * TB, TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_D, ND);
#else
        cb_wait_front(CB_H, NH);
        const uint32_t lh = get_read_ptr(CB_H);
        for (uint32_t n = 0; n < NH; n++) {
            noc_async_write(lh + n * TB16, page(h, i * NH + n, TB16), TB16);
        }
        cb_wait_front(CB_C, 1);
        noc_async_write(get_read_ptr(CB_C), page(c, i, TB), TB);
        noc_async_writes_flushed();
        cb_pop_front(CB_H, NH);
        cb_pop_front(CB_C, 1);
#endif
    }
#if !defined(PFGM_READER)
    noc_async_write_barrier();
#endif
}
