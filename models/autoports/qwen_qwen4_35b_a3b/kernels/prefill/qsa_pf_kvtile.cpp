// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// QSA prefill: the dense K / V gather fused (tt/qsa_prefill.py QSA_PF_KVTILE). Paged kv cache rows (token t: page
// bt[t / 128] * 32 + (t % 128) / 4 of 4 KiB, offset (t % 4) * 1 KiB; k 256 bf16 | v 256 bf16) -> K and V [1, 1, Tp,
// 256] bf16 TILE (interleaved DRAM, 2 KiB tile pages, tile (g, tc) at page g * 8 + tc). Rows t >= T are zeros. Same
// bytes as gather to row-major + ttnn.to_layout(TILE) + ttnn.slice (the unfused path). Runtime args: kv_addr, bt_addr
// (DRAM u32, 256 block ids per 1 KiB page), K addr, V addr, T, g0, g1 (this RISC's 32-row groups), scratch offset in CB
// 0 (one half per RISC)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

namespace {
FORCE_INLINE uint64_t pg(uint32_t addr, uint32_t page, uint32_t p, uint32_t off) {
    return get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, addr + (p / NUM_DRAM_BANKS) * page + off);
}
}  // namespace

void kernel_main() {
    const uint32_t kv_addr = get_arg_val<uint32_t>(0);
    const uint32_t bt_addr = get_arg_val<uint32_t>(1);
    const uint32_t k_addr = get_arg_val<uint32_t>(2);
    const uint32_t v_addr = get_arg_val<uint32_t>(3);
    const uint32_t T = get_arg_val<uint32_t>(4);
    const uint32_t g0 = get_arg_val<uint32_t>(5);
    const uint32_t g1 = get_arg_val<uint32_t>(6);
    // L1: 1 KiB block-id page + 32 rows x 1 KiB + 16 tiles x 2 KiB (8 K tiles, 8 V tiles)
    const uint32_t scr = get_write_ptr(0) + get_arg_val<uint32_t>(7);
    if (g0 >= g1) {
        return;
    }
    volatile tt_l1_ptr uint32_t* btp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    const uint32_t in_a = scr + 1024;
    const uint32_t out_a = in_a + 32 * 1024;
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(in_a);
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_a);
    uint32_t bpage = 0xFFFFFFFFu;
    for (uint32_t g = g0; g < g1; g++) {
        const uint32_t t0 = g * 32;
        const uint32_t nv = t0 >= T ? 0 : (T - t0 < 32 ? T - t0 : 32);  // valid rows of this group
        if (nv > 0) {
            const uint32_t blk = t0 / 128;
            if (blk / 256 != bpage) {
                bpage = blk / 256;
                noc_async_read(pg(bt_addr, 1024, bpage, 0), scr, 1024);
                noc_async_read_barrier();
            }
            const uint32_t p0 = btp[blk % 256] * 32 + (t0 % 128) / 4;
            const uint32_t np = (nv + 3) / 4;
            for (uint32_t j = 0; j < np; j++) {
                noc_async_read(pg(kv_addr, 4096, p0 + j, 0), in_a + j * 4096, 4096);
            }
            noc_async_read_barrier();
        }
        // rows >= nv: zeros
        for (uint32_t w = nv * 256; w < 32 * 256; w++) {
            in[w] = 0;
        }
        // tilize: row r, 16-column segment s (8 words) -> tile s / 2 (K 0..7, V 8..15), face (r / 16) * 2 + s % 2,
        // face row r % 16
        for (uint32_t r = 0; r < 32; r++) {
            const uint32_t fr = (r / 16) * 2;
            const uint32_t ro = (r % 16) * 8;  // words
            for (uint32_t s = 0; s < 32; s++) {
                volatile tt_l1_ptr uint32_t* src = in + r * 256 + s * 8;
                volatile tt_l1_ptr uint32_t* dst = out + (s / 2) * 512 + (fr + s % 2) * 128 + ro;
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
                dst[4] = src[4];
                dst[5] = src[5];
                dst[6] = src[6];
                dst[7] = src[7];
            }
        }
        for (uint32_t tc = 0; tc < 8; tc++) {
            noc_async_write(out_a + tc * 2048, pg(k_addr, 2048, g * 8 + tc, 0), 2048);
            noc_async_write(out_a + (8 + tc) * 2048, pg(v_addr, 2048, g * 8 + tc, 0), 2048);
        }
        noc_async_write_barrier();
    }
}
