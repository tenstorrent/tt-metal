// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Row r of a [32, N] fp32 TILE tensor (one tile row, DRAM interleaved) -> fp32 ROW_MAJOR [1, N] (one DRAM page)
// (tt/prefill_gr.PfRowX): the last-token logits row without reading the whole tile row back to the host. A core
// copies the row's two 64 B segments of each of its tiles (faces (r / 16) * 2 and + 1) and writes them as one
// contiguous run. Bit copies. args: src, dst addresses, r, (tiles, cores) for pfca (3, 4).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

void kernel_main() {
    const uint32_t src = pfca::arg(0), dst = pfca::arg(1), r = pfca::arg(2);
    const uint32_t t0 = pfca::u0(3), nt = pfca::n(3);
    if (nt == 0) {
        return;
    }
    const uint32_t buf = get_write_ptr(0);
    const uint32_t fo = ((r / 16) * 512 + (r % 16) * 16) * 4;
    for (uint32_t t = 0; t < nt; t++) {
        const uint32_t p = t0 + t;
        const uint64_t s = get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, src + (p / NUM_DRAM_BANKS) * 4096);
        noc_async_read(s + fo, buf + t * 128, 64);
        noc_async_read(s + fo + 1024, buf + t * 128 + 64, 64);
    }
    noc_async_read_barrier();
    noc_async_write(buf, get_noc_addr_from_bank_id<true>(0, dst) + t0 * 128, nt * 128);
    noc_async_write_barrier();
}
