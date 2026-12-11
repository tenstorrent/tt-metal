// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Prefill DRAM -> DRAM tile gather (tt/prefill_gather.py): re-lays out weight tiles between the decode layouts (DRAM
// width-sharded banks: Matvec / Experts) and standard interleaved TILE tensors, through L1, no compute.
// A table of entries (src word, dst word); a word = tensor id (bits 31-28) | index (bits 27-0). Tensor t (runtime
// args): address, kind (0: interleaved, index = page; 1: bank-sharded, index = bank * shard_pages + pos), shard_pages.
// Runtime args: table address (DRAM interleaved, pages of 8 entries = 64 B), first entry (multiple of 8), entry count,
// page bytes, then 4 x 3 tensor words. CB 0: scratch of BATCH pages + the table chunk.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

constexpr uint32_t BATCH = 16;

void kernel_main() {
    const uint32_t tab = pfca::arg(0);
#if defined(PF_CARGS)  // (n entries, nc) at 1, 2: the host split (multiples of 8, the last core takes the rest)
    const uint32_t gi_ = pfca::core_index(), gn_ = pfca::arg(1), gc_ = pfca::arg(2);
    const uint32_t e0 = gi_ < gc_ ? (gi_ * gn_ / gc_) / 8 * 8 : gn_;
    const uint32_t e1_ = gi_ + 1 < gc_ ? ((gi_ + 1) * gn_ / gc_) / 8 * 8 : gn_;
    const uint32_t ne = e1_ - e0;
#else
    const uint32_t e0 = get_arg_val<uint32_t>(1);
    const uint32_t ne = get_arg_val<uint32_t>(2);
#endif
    const uint32_t pb = pfca::arg(3);
    uint32_t addr[4], kind[4], shp[4];
    for (uint32_t t = 0; t < 4; t++) {
        addr[t] = pfca::arg(4 + 3 * t);
        kind[t] = pfca::arg(5 + 3 * t);
        shp[t] = pfca::arg(6 + 3 * t);
    }
    const uint32_t scr = get_write_ptr(0);
    const uint32_t tl1 = scr + BATCH * pb;
    auto loc = [&](uint32_t w) -> uint64_t {
        const uint32_t t = w >> 28, i = w & 0x0FFFFFFFu;
        if (kind[t] == 0) {
            return get_noc_addr_from_bank_id<true>(i % NUM_DRAM_BANKS, addr[t] + (i / NUM_DRAM_BANKS) * pb);
        }
        return get_noc_addr_from_bank_id<true>(i / shp[t], addr[t] + (i % shp[t]) * pb);
    };
    for (uint32_t b = 0; b < ne; b += BATCH) {
        const uint32_t n = ne - b < BATCH ? ne - b : BATCH;
        // table entries [e0 + b, + n): interleaved pages of 8 entries (64 B); e0 and b are multiples of 8
        const uint32_t p0 = (e0 + b) / 8;
        for (uint32_t p = 0; p < (n + 7) / 8; p++) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>((p0 + p) % NUM_DRAM_BANKS, tab + ((p0 + p) / NUM_DRAM_BANKS) * 64),
                tl1 + p * 64,
                64);
        }
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* te = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tl1);
        for (uint32_t i = 0; i < n; i++) {
            noc_async_read(loc(te[2 * i]), scr + i * pb, pb);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; i++) {
            noc_async_write(scr + i * pb, loc(te[2 * i + 1]), pb);
        }
        noc_async_write_barrier();
    }
}
