// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill: list-driven copy between two interleaved DRAM tensors (cache writes / gathers; tt/qsa_prefill.py).
// Runtime args: src_addr, src_page, dst_addr, dst_page, unit (bytes, <= UNIT_MAX), tbl_addr, e0, e1,
// scratch offset in CB 0 (one half per RISC)
// Table: DRAM u32, page 1 KiB = 64 entries of (src_page, src_off, dst_page, dst_off). This RISC copies entries [e0,
// e1). Pages are multiples of the 64-B DRAM alignment: page p lives in bank p % NUM_DRAM_BANKS at addr + (p / NB) *
// page.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/prefill/pf_cargs.hpp"

namespace {
constexpr uint32_t NBUF = 8;
constexpr uint32_t UNIT_MAX = 4096;

FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    const uint32_t src_addr = pfca::arg(0);
    const uint32_t src_page = pfca::arg(1);
    const uint32_t dst_addr = pfca::arg(2);
    const uint32_t dst_page = pfca::arg(3);
    const uint32_t unit = pfca::arg(4);
    const uint32_t tbl_addr = pfca::arg(5);
#if defined(PF_CARGS)  // (n, per) at 6, 7: RISC r = 2 core + QPF_RISC copies entries [r per, (r + 1) per) of n
    const uint32_t r_ = 2 * pfca::core_index() + QPF_RISC, n_ = pfca::arg(6), per_ = pfca::arg(7);
    const uint32_t e0 = r_ * per_ < n_ ? r_ * per_ : n_;
    const uint32_t e1 = (r_ + 1) * per_ < n_ ? (r_ + 1) * per_ : n_;
#else
    const uint32_t e0 = get_arg_val<uint32_t>(6);
    const uint32_t e1 = get_arg_val<uint32_t>(7);
#endif
    // L1 scratch: CB 0, this RISC's half at byte offset arg 8: 1 KiB table page + NBUF * UNIT_MAX data
#if defined(PF_CARGS)
    const uint32_t scr = get_write_ptr(0) + QPF_RISC * pfca::arg(8);
#else
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(8);
#endif
    if (e0 >= e1) {
        return;
    }
    volatile tt_l1_ptr uint32_t* tb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    const uint32_t data = scr + 1024;
    uint32_t tpage = 0xFFFFFFFF;
    uint32_t e = e0;
    while (e < e1) {
        const uint32_t n = (e1 - e) < NBUF ? (e1 - e) : NBUF;
        // entries e .. e + n - 1 may straddle a table page: read entry words per entry
        uint32_t ent[NBUF][4];
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t q = e + j;
            if (q / 64 != tpage) {
                tpage = q / 64;
                noc_async_read(pg(tbl_addr, 1024, tpage, 0), scr, 1024);
                noc_async_read_barrier();
            }
            for (uint32_t w = 0; w < 4; w++) {
                ent[j][w] = tb[(q % 64) * 4 + w];
            }
        }
        for (uint32_t j = 0; j < n; j++) {
            noc_async_read(pg(src_addr, src_page, ent[j][0], ent[j][1]), data + j * UNIT_MAX, unit);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; j++) {
            noc_async_write(data + j * UNIT_MAX, pg(dst_addr, dst_page, ent[j][2], ent[j][3]), unit);
        }
        noc_async_write_barrier();
        e += n;
    }
}
