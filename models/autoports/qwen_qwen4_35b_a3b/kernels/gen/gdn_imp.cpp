// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// GDN state import on the device (tt/generator.py import_gdn_state, QWEN4_GDN_IMP_DEV): the inverse of gdn_rec.cpp.
// One core per layer: (1) copies the slot's recurrent state, ns fp32 tiles (4096 B pages) at pages slot * ns .. of
// s_src (the decode state [B, 8, 128, 128], DRAM interleaved), to pages 0 .. ns - 1 of s_dst (the prefill carry's S),
// through L1 in chunks of 16 pages; (2) builds the prefill conv history hist [3, 2048] bf16 ROW_MAJOR (page = one step
// row of 4096 B) from the slot's conv records, rows 8 slot .. 8 slot + 7 of rec [B * 8, 1152] fp32 ROW_MAJOR (page =
// one row of 4608 B): hist word j (step * 2048 + channel) = record word tab[j] rounded to bf16 (nearest even, as the
// host path's fp32 -> bf16 upload).
// runtime args: rec, hist, tab (uint16 x 6144 in one DRAM page, bank 0), slot, s_src, s_dst, ns. CB 0: scratch.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t rec = get_arg_val<uint32_t>(0), hist = get_arg_val<uint32_t>(1);
    const uint32_t tab = get_arg_val<uint32_t>(2), slot = get_arg_val<uint32_t>(3);
    const uint32_t s_src = get_arg_val<uint32_t>(4), s_dst = get_arg_val<uint32_t>(5), ns = get_arg_val<uint32_t>(6);
    constexpr uint32_t HP = 4096, RP = 4608, NH = 3 * 2048, SP = 4096, SC = 16;
    const uint32_t base = get_write_ptr(0);
    for (uint32_t p0 = 0; p0 < ns; p0 += SC) {
        const uint32_t n = ns - p0 < SC ? ns - p0 : SC;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t p = slot * ns + p0 + i;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, s_src + (p / NUM_DRAM_BANKS) * SP),
                base + i * SP,
                SP);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t p = p0 + i;
            noc_async_write(
                base + i * SP,
                get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, s_dst + (p / NUM_DRAM_BANKS) * SP),
                SP);
        }
        noc_async_write_barrier();
    }
    const uint32_t rb = base, tb = rb + 8 * RP, hb = tb + NH * 2;
    for (uint32_t r = 0; r < 8; r++) {
        const uint32_t p = 8 * slot + r;
        noc_async_read(
            get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, rec + (p / NUM_DRAM_BANKS) * RP), rb + r * RP, RP);
    }
    noc_async_read(get_noc_addr_from_bank_id<true>(0, tab), tb, NH * 2);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rb);
    volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tb);
    volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hb);
    for (uint32_t j = 0; j < NH; j++) {
        const uint32_t x = o[t[j]];
        uint32_t b;
        if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu)) {
            b = (x >> 16) | 0x40u;  // NaN stays a (quiet) NaN
        } else {
            b = (x + 0x7FFFu + ((x >> 16) & 1u)) >> 16;  // round to nearest even
        }
        h[j] = (uint16_t)b;
    }
    for (uint32_t s = 0; s < 3; s++) {
        noc_async_write(
            hb + s * HP, get_noc_addr_from_bank_id<true>(s % NUM_DRAM_BANKS, hist + (s / NUM_DRAM_BANKS) * HP), HP);
    }
    noc_async_write_barrier();
}
