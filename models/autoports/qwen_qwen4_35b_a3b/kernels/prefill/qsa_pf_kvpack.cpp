// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// K1 (tbperf) QWEN4_KV_FMT=bfp8: QSA prefill cache write. Chunk rows (row-major bf16 [Sp, 512], 1 KiB pages: k 256 |
// v 256) -> bfp8_b group pages of the kv cache (tt/kvfmt.py: group id g at page g / 2 of 4608 B, byte (g % 2) * 2304).
// Table: DRAM u32, 1 KiB pages of 64 entries (row i0, group id g, first row r0 in the group, rows n): one entry per
// group the chunk touches; a group's rows are packed by one RISC (read-modify-write of the 2304-B group page: rows
// outside [r0, r0 + n) keep their bytes). Runtime args: rows addr, kv addr, table addr, e0, e1 (this RISC's entries),
// scratch offset in CB 0 (one half per RISC).
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/kv_bfp8.hpp"

namespace {
constexpr uint32_t NB = 4;  // groups per batch
constexpr uint32_t GP = 2304, KVP = 4608, ROWB = 1024;

FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    const uint32_t rows_addr = get_arg_val<uint32_t>(0);
    const uint32_t kv_addr = get_arg_val<uint32_t>(1);
    const uint32_t tbl_addr = get_arg_val<uint32_t>(2);
    const uint32_t e0 = get_arg_val<uint32_t>(3);
    const uint32_t e1 = get_arg_val<uint32_t>(4);
    // L1: 1 KiB table page, NB group pages, NB x 4 rows
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(5);
    if (e0 >= e1) {
        return;
    }
    volatile tt_l1_ptr uint32_t* tb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    const uint32_t gpa = scr + 1024, rwa = gpa + NB * GP;
    uint32_t tpage = 0xFFFFFFFF;
    for (uint32_t e = e0; e < e1;) {
        const uint32_t n = (e1 - e) < NB ? (e1 - e) : NB;
        uint32_t ent[NB][4];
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
            const uint32_t g = ent[j][1];
            noc_async_read(pg(kv_addr, KVP, g >> 1, (g & 1) * GP), gpa + j * GP, GP);
            for (uint32_t k = 0; k < ent[j][3]; k++) {
                noc_async_read(pg(rows_addr, ROWB, ent[j][0] + k, 0), rwa + (j * 4 + k) * ROWB, ROWB);
            }
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        for (uint32_t j = 0; j < n; j++) {
            volatile tt_l1_ptr uint8_t* p8 = reinterpret_cast<volatile tt_l1_ptr uint8_t*>(gpa + j * GP);
            for (uint32_t k = 0; k < ent[j][3]; k++) {
                const uint32_t r = ent[j][2] + k;
                volatile tt_l1_ptr uint32_t* row =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rwa + (j * 4 + k) * ROWB);
                for (uint32_t b = 0; b < 32; b++) {
                    p8[b * 4 + r] = bfp8_enc16(row + b * 8, p8 + 128 + b * 64 + r * 16);
                }
            }
            const uint32_t g = ent[j][1];
            noc_async_write(gpa + j * GP, pg(kv_addr, KVP, g >> 1, (g & 1) * GP), GP);
        }
        noc_async_write_barrier();
        e += n;
    }
}
