// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Result-row producer (test_xw): one of a group's 25 cores, which owns a column slice (SEG bytes at byte OFF) of every
// result row. Per 32-row tile t of its group (in order), its 32 slices go out of a two-tile source ring, posted:
// MODE 0 (direct, the stream's QY today): each slice straight to its row's DRAM page (the tile's destination list,
// one 128 B page of DL, read ahead into a two-entry buffer); MODE 1 (collectors): all 32 into staging slot
// (t / NCY) % NSL of collector t % NCY (this group's half of its staging), once that collector has freed the slot (its
// freed-tile count, word c of CRED here); once the slices have left, + 1 on the slot's arrival word there (same NoC
// and VC, behind them). Word 0 of each slice: row id * 32 + j (the host's check).
// CT: 0 MODE, 1 NT (tiles a group), 2 ROWB, 3 OUT base, 4 DL base, 5 SRC, 6 DBUF, 7 CRED, 8 STAGE, 9 NSL, 10 ARR,
//     11 ST, 12 NCY, 13 FENCE row (MODE 0: the posted writes' fence, one acknowledged 4 B write a DRAM bank)
// RT: 0 g, 1 j, 2 SEG, 3 OFF, 4 gi (the group's half of the collectors' staging), 5 .. 5 + NCY collector xy (x | y << 16)
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t MODE = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t ROWB = get_compile_time_arg_val(2);
    constexpr uint32_t OUT = get_compile_time_arg_val(3);
    constexpr uint32_t DL = get_compile_time_arg_val(4);
    constexpr uint32_t SRC = get_compile_time_arg_val(5);
    constexpr uint32_t DBUF = get_compile_time_arg_val(6);
    constexpr uint32_t CRED = get_compile_time_arg_val(7);
    constexpr uint32_t STAGE = get_compile_time_arg_val(8);
    constexpr uint32_t NSL = get_compile_time_arg_val(9);
    constexpr uint32_t ARR = get_compile_time_arg_val(10);
    constexpr uint32_t ST = get_compile_time_arg_val(11);
    constexpr uint32_t NCY = get_compile_time_arg_val(12);
    constexpr uint32_t FENCE = get_compile_time_arg_val(13);
    constexpr uint32_t SLOTB = 32 * ROWB;
    const uint32_t g = get_arg_val<uint32_t>(0), j = get_arg_val<uint32_t>(1), seg = get_arg_val<uint32_t>(2);
    const uint32_t off = get_arg_val<uint32_t>(3), gi = get_arg_val<uint32_t>(4);
    uint32_t cxy[NCY];
    for (uint32_t i = 0; i < NCY; ++i) {
        cxy[i] = get_arg_val<uint32_t>(5 + i);
    }
    auto W = [](uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); };
    const InterleavedAddrGen<true> os{.bank_base_address = OUT, .page_size = ROWB};
    const InterleavedAddrGen<true> dls{.bank_base_address = DL, .page_size = 128};
    const uint32_t t0 = wall();
    if constexpr (MODE == 0) {
        noc_async_read(dls.get_noc_addr(g * NT), DBUF, 128);
    }
    for (uint32_t t = 0; t < NT; ++t) {
        const uint32_t src = SRC + (t & 1) * 32 * seg;
        const uint32_t rid0 = (g * NT + t) * 32;
        if constexpr (MODE == 0) {
            noc_async_read_barrier();
            if (t + 1 < NT) {
                noc_async_read(dls.get_noc_addr(g * NT + t + 1), DBUF + ((t + 1) & 1) * 128, 128);
            }
        } else {
            const uint32_t c = t % NCY, k = t / NCY;
            do {
                invalidate_l1_cache();
            } while (k >= *W(CRED + c * 16) + NSL);
        }
        while (!ncrisc_noc_posted_writes_sent(noc_index)) {
        }
        for (uint32_t r = 0; r < 32; ++r) {
            *W(src + r * seg) = (rid0 + r) * 32 + j;
        }
        if constexpr (MODE == 0) {
            volatile tt_l1_ptr uint32_t* dst = W(DBUF + (t & 1) * 128);
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(
                    src + r * seg, os.get_noc_addr(dst[r], off), seg);
            }
        } else {
            const uint32_t c = t % NCY, s = (t / NCY) % NSL, xy = cxy[c];
            const uint64_t base = get_noc_addr(xy & 0xFFFF, xy >> 16, STAGE + (gi * NSL + s) * SLOTB + off);
            for (uint32_t r = 0; r < 32; ++r) {
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(src + r * seg, base + r * ROWB, seg);
            }
            while (!ncrisc_noc_posted_writes_sent(noc_index)) {
            }
            noc_semaphore_inc(get_noc_addr(xy & 0xFFFF, xy >> 16, ARR + (gi * NSL + s) * 16), 1);
        }
    }
    if constexpr (MODE == 0) {
        noc_async_posted_writes_flushed();
        for (uint32_t b = 0; b < NUM_DRAM_BANKS; ++b) {
            noc_async_write(ST, os.get_noc_addr(FENCE + b), 4);
        }
        noc_async_write_barrier();
    } else {
        noc_async_atomic_barrier();
    }
    const uint32_t t1 = wall();
    W(ST)[0] = t0;
    W(ST)[1] = t1;
    W(ST)[2] = 0;
    W(ST)[3] = 0x10000 + g * 32 + j;
}
