// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill GR tail (pf_grx.hpp): data movement. -DPFG_READER: u / n tiles; otherwise the x writer.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_grx.hpp"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

using namespace pfgx;

namespace {
FORCE_INLINE uint64_t page(uint32_t addr, uint32_t p) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * TB);
}
}  // namespace

void kernel_main() {
    const uint32_t u = pfca::arg(0);
    const uint32_t x = pfca::arg(5);
    const uint32_t u0 = pfca::u0(6);
    const uint32_t nu = pfca::n(6);
#if defined(PFG_READER)
    uint32_t na[4];
    for (uint32_t b = 0; b < 4; b++) {
        na[b] = pfca::arg(1 + b);
    }
#endif
    for (uint32_t w = u0; w < u0 + nu; w++) {
        const uint32_t i = w / NT, n = w % NT;
#if defined(PFG_READER)
        cb_reserve_back(CB_U, 4);
        cb_reserve_back(CB_N, 4);
        const uint32_t lu = get_write_ptr(CB_U), ln = get_write_ptr(CB_N);
        for (uint32_t b = 0; b < 4; b++) {
            noc_async_read(page(u, i * 4 * NT + b * NT + n), lu + b * TB, TB);
            noc_async_read(page(na[b], i * NT + n), ln + b * TB, TB);
        }
        noc_async_read_barrier();
        cb_push_back(CB_U, 4);
        cb_push_back(CB_N, 4);
#else
        cb_wait_front(CB_O, 1);
        noc_async_write(get_read_ptr(CB_O), page(x, i * NT + n), TB);
        noc_async_writes_flushed();
        cb_pop_front(CB_O, 1);
#endif
    }
#if !defined(PFG_READER)
    noc_async_write_barrier();
#endif
}
