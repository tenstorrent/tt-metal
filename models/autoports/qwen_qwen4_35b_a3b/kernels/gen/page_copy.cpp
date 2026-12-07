// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// Generator state moves (tt/generator.py PageCopier): list-driven copy between ANY interleaved DRAM tensors in one
// launch. Runtime args: tbl_addr, tbl_page0 (the table's first 1 KiB page in the arena tensor), e0, e1, scratch
// offset in CB 0 (one half per RISC), base[0..7] (page bases).
// Table: DRAM u32, page 1 KiB = 32 entries of 8 words: (src_addr, src_page_bytes, src_page | kind << 28, src_off,
// dst_addr, dst_page_bytes, dst_page | kind << 28, dst_off | unit << 16); page = (page & 0x0FFFFFFF) + base[kind]
// (a table is built once, the call's slot / block go in the bases). Page p of a tensor lives in bank
// p % NUM_DRAM_BANKS at addr + (p / NB) * page_bytes. unit <= 4096 bytes, multiple of 16.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t NBUF = 8;
constexpr uint32_t UNIT_MAX = 4096;
constexpr uint32_t EPP = 32;  // entries per table page

FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    const uint32_t tbl_addr = get_arg_val<uint32_t>(0);
    const uint32_t tbl_page0 = get_arg_val<uint32_t>(1);
    const uint32_t e0 = get_arg_val<uint32_t>(2);
    const uint32_t e1 = get_arg_val<uint32_t>(3);
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(4);
    uint32_t base[8];
    for (uint32_t k = 0; k < 8; k++) {
        base[k] = get_arg_val<uint32_t>(5 + k);
    }
    if (e0 >= e1) {
        return;
    }
    volatile tt_l1_ptr uint32_t* tb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    const uint32_t data = scr + 1024;
    uint32_t tpage = 0xFFFFFFFF;
    uint32_t e = e0;
    while (e < e1) {
        const uint32_t n = (e1 - e) < NBUF ? (e1 - e) : NBUF;
        uint32_t ent[NBUF][8];
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t q = e + j;
            if (q / EPP != tpage) {
                tpage = q / EPP;
                noc_async_read(pg(tbl_addr, 1024, tbl_page0 + tpage, 0), scr, 1024);
                noc_async_read_barrier();
            }
            for (uint32_t w = 0; w < 8; w++) {
                ent[j][w] = tb[(q % EPP) * 8 + w];
            }
            ent[j][2] = (ent[j][2] & 0x0FFFFFFFu) + base[ent[j][2] >> 28];
            ent[j][6] = (ent[j][6] & 0x0FFFFFFFu) + base[ent[j][6] >> 28];
        }
        for (uint32_t j = 0; j < n; j++) {
            noc_async_read(pg(ent[j][0], ent[j][1], ent[j][2], ent[j][3]), data + j * UNIT_MAX, ent[j][7] >> 16);
        }
        noc_async_read_barrier();
        for (uint32_t j = 0; j < n; j++) {
            noc_async_write(
                data + j * UNIT_MAX, pg(ent[j][4], ent[j][5], ent[j][6], ent[j][7] & 0xFFFF), ent[j][7] >> 16);
        }
        noc_async_write_barrier();
        e += n;
    }
}
