// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Result-row collector (test_xw; the stream port of ws_expert's l5_ycoll.cpp): next to one DRAM bank, serving the
// tiles t = CC + NCY k of the two groups on its side. Each group (gi) has NSL staging slots of 32 rows of ROWB; tile k
// of group gi is complete when slot k % NSL's arrival word reaches NP (k / NSL + 1) (one + 1 from each of the group's
// NP cores once its slices have left). Whichever group's next tile is complete first: its 32 rows go whole to their
// destination pages (the tile's destination list, read ahead), posted; once they have left, k + 1 into word CC of
// CRED on the group's NP cores. SINK: no row writes (the cores' traffic and the protocol only). At the end the posted
// writes are fenced (an acknowledged 4 B write into this bank's spare row).
// CT: 0 NT (tiles a group), 1 ROWB, 2 OUT base, 3 DL base, 4 STAGE, 5 NSL, 6 ARR, 7 CRED, 8 ST, 9 NCY, 10 SINK,
//     11 DBUF (two 128 B entries), 12 FENCE row, 13 NP
// RT: 0 b (this collector's bank), 1 CC, 2 g of half 0, 3 g of half 1, 4 .. 4 + 2 NP the cores' xy (half 0, half 1)
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t NT = get_compile_time_arg_val(0);
    constexpr uint32_t ROWB = get_compile_time_arg_val(1);
    constexpr uint32_t OUT = get_compile_time_arg_val(2);
    constexpr uint32_t DL = get_compile_time_arg_val(3);
    constexpr uint32_t STAGE = get_compile_time_arg_val(4);
    constexpr uint32_t NSL = get_compile_time_arg_val(5);
    constexpr uint32_t ARR = get_compile_time_arg_val(6);
    constexpr uint32_t CRED = get_compile_time_arg_val(7);
    constexpr uint32_t ST = get_compile_time_arg_val(8);
    constexpr uint32_t NCY = get_compile_time_arg_val(9);
    constexpr bool SINK = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t DBUF = get_compile_time_arg_val(11);
    constexpr uint32_t FENCE = get_compile_time_arg_val(12);
    constexpr uint32_t NP = get_compile_time_arg_val(13);
    constexpr uint32_t SLOTB = 32 * ROWB;
    const uint32_t b = get_arg_val<uint32_t>(0), cc = get_arg_val<uint32_t>(1);
    const uint32_t gs[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    uint32_t pxy[2 * NP];
    for (uint32_t i = 0; i < 2 * NP; ++i) {
        pxy[i] = get_arg_val<uint32_t>(4 + i);
    }
    auto W = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };
    const InterleavedAddrGen<true> os{.bank_base_address = OUT, .page_size = ROWB};
    const InterleavedAddrGen<true> dls{.bank_base_address = DL, .page_size = 128};
    const uint32_t K = (NT - cc + NCY - 1) / NCY;  // (this collector's tiles a group)
    const uint32_t t0 = wall();
    uint32_t k[2] = {0, 0};
    for (uint32_t h = 0; h < 2; ++h) {
        noc_async_read(dls.get_noc_addr(gs[h] * NT + cc), DBUF + h * 128, 128);
    }
    while (k[0] < K || k[1] < K) {
        for (uint32_t h = 0; h < 2; ++h) {
            if (k[h] >= K) {
                continue;
            }
            const uint32_t s = k[h] % NSL;
            invalidate_l1_cache();
            if (*W(ARR + (h * NSL + s) * 16) < NP * (k[h] / NSL + 1)) {
                continue;
            }
            noc_async_read_barrier();
            if (!SINK) {
                volatile tt_l1_ptr uint32_t* dst = W(DBUF + h * 128);
                const uint32_t src = STAGE + (h * NSL + s) * SLOTB;
                for (uint32_t r = 0; r < 32; ++r) {
                    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                        src + r * ROWB, os.get_noc_addr(dst[r]), ROWB);
                }
            }
            ++k[h];
            if (k[h] < K) {
                noc_async_read(dls.get_noc_addr(gs[h] * NT + cc + NCY * k[h]), DBUF + h * 128, 128);
            }
            while (!ncrisc_noc_posted_writes_sent(noc_index)) {
            }
            for (uint32_t i = 0; i < NP; ++i) {
                const uint32_t xy = pxy[h * NP + i];
                noc_inline_dw_write(get_noc_addr(xy & 0xFFFF, xy >> 16, CRED + cc * 16), k[h]);
            }
        }
    }
    noc_async_posted_writes_flushed();
    if (!SINK) {
        noc_async_write(ST, os.get_noc_addr(FENCE + b), 4);
    }
    noc_async_write_barrier();
    const uint32_t t1 = wall();
    W(ST)[0] = t0;
    W(ST)[1] = t1;
    W(ST)[2] = 0;
    W(ST)[3] = 0x20000 + b;
}
