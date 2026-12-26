// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Data movement of ctx_compute.cpp (BRISC, NoC1): the taps the layers left in DRAM (dm.cpp, tap), the activation ring,
// the all-gather of c, and the K / V tiles of the drafter's five layers into their DRAM blocks. A core holds the rows of
// both half-chunks of the layers' program (TNH halves of TR rows per team): R = TNH * TR.
#include "dm.hpp"
#include "team.hpp"

constexpr uint32_t CTRL_W = 128;  // words read of each control page: up to the block table

void read_tap(uint32_t k) {
    const InterleavedAddrGen<true> g = {.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = T32};
    for (uint32_t i = 0; i < R; ++i)
        for (uint32_t c = 0; c < 8; ++c)
            noc_async_read(g.get_noc_addr(((k * TNH + i / TR) * 4 * TR + team * TR + i % TR) * 208 + s * 8 + c),
                           ar + O_X + (i * 8 + c) * T32, T32);
}
// word w of the block that row i of this core belongs to: 0: position / 128, 1: physical block
inline uint32_t block_word(uint32_t i, uint32_t w) {
    return rd_word(ar + O_CTRL + 4 * (i / TR * CTRL_W + 64 + (team * TR + i % TR) / 4 * 4 + w));
}

void kernel_main() {
    s = get_arg_val<uint32_t>(0);
    team = get_arg_val<uint32_t>(1);
    sync = get_arg_val<uint32_t>(2);
    fab[0] = get_arg_val<uint32_t>(3);
    fab[1] = get_arg_val<uint32_t>(4);
    rup = get_arg_val<uint32_t>(5);
    rdn = get_arg_val<uint32_t>(6);
    for (uint32_t i = 0; i < 15; ++i) rect[i / 5][i % 5] = get_arg_val<uint32_t>(7 + i);
    for (uint32_t i = 0; i < 26; ++i) xy[i] = get_arg_val<uint32_t>(22 + i);
    client = sync + 16 * (8 + (team * 26 + s) / 2);
    ar = get_write_ptr(CB_A32);
    Popped ip(CB_IN);
    inpop = &ip;
    in = get_write_ptr(CB_IN);
    ts(40);
    const InterleavedAddrGen<true> gc = {.bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = CTRL_BYTES};
    for (uint32_t h = 0; h < TNH; ++h) noc_async_read(gc.get_noc_addr(h), ar + O_CTRL + h * CTRL_W * 4, CTRL_W * 4);
    const InterleavedAddrGen<true> gk = {.bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = T16};
    for (uint32_t i = 0; i < 9; ++i) noc_async_read(gk.get_noc_addr(i), ar + O_CST + i * T16, T16);
    read_tap(0);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const bool kcore = s < 20 && !(s & 1);
    if (kcore) {  // cos / sin of the core's rows, gain of the layer's k_norm: here before the all-gather
        const InterleavedAddrGen<true> gr = {.bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = T16};
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t pos = block_word(i, 0) * 4 + (team * TR + i % TR) % 4;
            for (uint32_t k = 0; k < 4; ++k) noc_async_read(gr.get_noc_addr(pos * 4 + k), ar + O_CS + (i * 4 + k) * T16, T16);
        }
        const InterleavedAddrGen<true> gg = {.bank_base_address = get_common_arg_val<uint32_t>(4), .page_size = T32};
        for (uint32_t d = 0; d < 4; ++d) noc_async_read(gg.get_noc_addr(s / 4 * 4 + d), ar + O_GN + d * T32, T32);
    }
    tok_push(CB_TD);
    for (uint32_t k = 0; k < 5; ++k) {
        tok_wait(CB_TC);  // xn, X is free
        if (k < 4) read_tap(k + 1);
        ring(true, 8 * R);
        noc_async_read_barrier();
        if (k < 4) tok_push(CB_TD);
        ts(41);
    }
    tok_wait(CB_TC);  // this chip's columns of c
    const uint32_t ag = word(2)[2] + 3 * AR_PKTS, p0 = word(7)[0], p1 = word(7)[1];
    raise();
    wait_ge(word(1), ag);
    wait_ge(word(7), p0 + 1);  // the fabric cores have read them
    wait_ge(word(7) + 1, p1 + 1);
    word(2)[2] = ag;
    tok_push(CB_TD);
    ts(42);
    norm();
    tok_wait(CB_TC);
    ts(43);
    ring(true, 8 * R);
    ts(44);
    if (s < 20) {
        tok_wait(CB_TC);
        const uint32_t kvb = get_common_arg_val<uint32_t>(5 + s / 2), src = get_write_ptr(CB_KO);
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t p = block_word(i, 1), j = (team * TR + i % TR) % 4;
            if (p == NONE) continue;
            const uint64_t a = get_noc_addr_from_bank_id<true>(p % 8, kvb + (p / 8) * 34816);
            if (kcore) {
                for (uint32_t d = 0; d < 4; ++d) noc_async_write(src + (i * 4 + d) * 1088, a + (d * 4 + j) * 1088, 1088);
            } else {
                noc_async_write(src + i * 4 * 1088, a + (16 + j * 4) * 1088, 4 * 1088);
            }
        }
    }
    ts(45);
#if PROF
    *word(4) = ts_i;
#endif
    noc_async_full_barrier();
}
