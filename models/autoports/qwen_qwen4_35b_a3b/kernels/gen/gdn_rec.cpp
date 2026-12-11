// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// GDN conv hand-off on the device (tt/generator.py write_gdn_state, QWEN4_GDN_XFER_DEV): one core per layer turns the
// prefill's conv history hist [3, 2048] bf16 ROW_MAJOR (DRAM interleaved, page = one step row of 4096 B) into that
// layer's decode conv records for one slot: rows 8 slot .. 8 slot + 7 of rec [B * 8, 1152] fp32 ROW_MAJOR (page = one
// row of 4608 B). Word w of the slot's 8 x 1152 record words = hist word tab[w] (index step * 2048 + channel, the
// map of gdn_layout.conv_to_records) as fp32 (bf16 bits << 16, exact), or 0 where tab[w] = 0xFFFF.
// With ns > 0 the core first copies the layer's recurrent state: ns fp32 tiles (4096 B pages) of s_src (DRAM
// interleaved) to pages slot * ns .. of s_dst, through L1 in chunks of 16 pages (= ttnn.copy into the slot).
// runtime args: hist, rec, tab (uint16 x 9216 in one DRAM page, bank 0), slot, s_src, s_dst, ns. CB 0: scratch
// (hist | tab | records; the S chunks use it first)
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t hist = get_arg_val<uint32_t>(0), rec = get_arg_val<uint32_t>(1);
    const uint32_t tab = get_arg_val<uint32_t>(2), slot = get_arg_val<uint32_t>(3);
    constexpr uint32_t HP = 4096, RP = 4608, NW = 8 * 1152;
    const uint32_t s_src = get_arg_val<uint32_t>(4), s_dst = get_arg_val<uint32_t>(5), ns = get_arg_val<uint32_t>(6);
    const uint32_t hb = get_write_ptr(0), tb = hb + 3 * HP, ob = tb + NW * 2;
    constexpr uint32_t SP = 4096, SC = 16;
    for (uint32_t p0 = 0; p0 < ns; p0 += SC) {
        const uint32_t n = ns - p0 < SC ? ns - p0 : SC;
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t p = p0 + i;
            noc_async_read(
                get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, s_src + (p / NUM_DRAM_BANKS) * SP),
                hb + i * SP,
                SP);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t p = slot * ns + p0 + i;
            noc_async_write(
                hb + i * SP,
                get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, s_dst + (p / NUM_DRAM_BANKS) * SP),
                SP);
        }
        noc_async_write_barrier();
    }
    for (uint32_t s = 0; s < 3; s++) {
        noc_async_read(
            get_noc_addr_from_bank_id<true>(s % NUM_DRAM_BANKS, hist + (s / NUM_DRAM_BANKS) * HP), hb + s * HP, HP);
    }
    noc_async_read(get_noc_addr_from_bank_id<true>(0, tab), tb, NW * 2);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint16_t* h = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hb);
    volatile tt_l1_ptr uint16_t* t = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tb);
    volatile tt_l1_ptr uint32_t* o = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ob);
    for (uint32_t w = 0; w < NW; w++) {
        const uint32_t v = t[w];
        o[w] = v == 0xFFFF ? 0u : (uint32_t)h[v] << 16;
    }
    for (uint32_t r = 0; r < 8; r++) {
        const uint32_t p = 8 * slot + r;
        noc_async_write(
            ob + r * RP, get_noc_addr_from_bank_id<true>(p % NUM_DRAM_BANKS, rec + (p / NUM_DRAM_BANKS) * RP), RP);
    }
    noc_async_write_barrier();
}
