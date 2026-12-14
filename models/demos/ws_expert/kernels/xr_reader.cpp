// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Bank reader (test_xrd): reads whole x rows (one PB-byte page each) of its own DRAM bank on RNOC, at most INFL in
// flight (transaction ids 1 .. INFL), and writes each row's NPC K-pieces (PIECE bytes) into slot s % R of the ring of
// the NPC consumers of the row's group, on WNOC. Entries come sorted by (block s / 32, group, s); when the block
// changes, or before waiting for credits, the rows delivered since the last signal are flushed and each consumer's
// block counter is incremented by their count. Credits: consumer i writes its consumed block count to CRED + 16 i.
// CT: 0 PB, 1 PIECE, 2 NPC, 3 x DRAM base, 4 INFL, 5 RNOC, 6 WNOC, 7 RING, 8 R, 9 NBLK, 10 CNT, 11 CRED, 12 LIST,
//     13 BUF, 14 ST, 15 NCONS, 16 G, 17 KO (knockouts: 1 read only - no forwarding / signals / credits,
//     2 no write flush before a slot is reused)
// RT: 0 entries, 1 id, 2 .. 2 + NCONS consumer NoC xy (x | y << 16)
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t PB = get_compile_time_arg_val(0);
    constexpr uint32_t PIECE = get_compile_time_arg_val(1);
    constexpr uint32_t NPC = get_compile_time_arg_val(2);
    constexpr uint32_t XB = get_compile_time_arg_val(3);
    constexpr uint32_t INFL = get_compile_time_arg_val(4);
    constexpr uint8_t RNOC = get_compile_time_arg_val(5);
    constexpr uint8_t WNOC = get_compile_time_arg_val(6);
    constexpr uint32_t RING = get_compile_time_arg_val(7);
    constexpr uint32_t R = get_compile_time_arg_val(8);
    constexpr uint32_t NBLK = get_compile_time_arg_val(9);
    constexpr uint32_t CNT = get_compile_time_arg_val(10);
    constexpr uint32_t CRED = get_compile_time_arg_val(11);
    constexpr uint32_t LIST = get_compile_time_arg_val(12);
    constexpr uint32_t BUF = get_compile_time_arg_val(13);
    constexpr uint32_t ST = get_compile_time_arg_val(14);
    constexpr uint32_t NCONS = get_compile_time_arg_val(15);
    constexpr uint32_t G = get_compile_time_arg_val(16);
    constexpr uint32_t KO = get_compile_time_arg_val(17);
    static_assert(INFL >= 1 && INFL <= 15 && NCONS == NPC * G);
    const uint32_t nent = get_arg_val<uint32_t>(0);
    const uint32_t id = get_arg_val<uint32_t>(1);
    uint32_t cxy[NCONS];
    for (uint32_t i = 0; i < NCONS; ++i) {
        cxy[i] = get_arg_val<uint32_t>(2 + i);
    }
    const InterleavedAddrGen<true> xg{.bank_base_address = XB, .page_size = PB};
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(LIST);
    volatile tt_l1_ptr uint32_t* cred = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CRED);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ST);
    uint32_t pend[G];
    for (uint32_t g = 0; g < G; ++g) {
        pend[g] = 0;
    }
    uint32_t curblk = 0;
    auto signal_all = [&]() {
        bool any = false;
        for (uint32_t g = 0; g < G; ++g) {
            any |= pend[g] != 0;
        }
        if (!any) {
            return;
        }
        noc_async_writes_flushed(WNOC);
        for (uint32_t g = 0; g < G; ++g) {
            if (pend[g]) {
                for (uint32_t c = 0; c < NPC; ++c) {
                    const uint32_t xy = cxy[g * NPC + c];
                    noc_semaphore_inc(
                        get_noc_addr(xy & 0xFFFF, xy >> 16, CNT + (curblk % NBLK) * 16, WNOC), pend[g], WNOC);
                }
                pend[g] = 0;
            }
        }
    };
    auto credit_ok = [&](uint32_t g, uint32_t blk) {
        for (uint32_t c = 0; c < NPC; ++c) {
            if (cred[(g * NPC + c) * 4] + NBLK <= blk) {
                return false;
            }
        }
        return true;
    };
    const uint32_t t0 = wall();
    uint32_t issued = 0, done = 0;
    while (done < nent) {
        while (issued < nent && issued - done < INFL) {
            const uint32_t slot = issued % INFL;
            if (!(KO & 3) && issued >= INFL) {
                noc_async_writes_flushed(WNOC);  // (the slot's previous row has left)
            }
            noc_async_read_set_trid(1 + slot, RNOC);
            noc_async_read(xg.get_noc_addr(list[2 * issued], 0, RNOC), BUF + slot * PB, PB, RNOC);
            ++issued;
        }
        const uint32_t slot = done % INFL;
        while (!ncrisc_noc_read_with_transaction_id_flushed(RNOC, 1 + slot)) {
        }
        if constexpr (KO & 1) {
            ++done;
            continue;
        }
        const uint32_t w = list[2 * done + 1], g = w >> 24, s = w & 0xFFFFFF, blk = s / 32;
        if (blk != curblk) {
            signal_all();
            curblk = blk;
        }
        if (!credit_ok(g, blk)) {
            signal_all();
            while (!credit_ok(g, blk)) {
            }
        }
        const uint32_t dst = RING + (s % R) * PIECE;
        for (uint32_t c = 0; c < NPC; ++c) {
            const uint32_t xy = cxy[g * NPC + c];
            noc_async_write(BUF + slot * PB + c * PIECE, get_noc_addr(xy & 0xFFFF, xy >> 16, dst, WNOC), PIECE, WNOC);
        }
        ++pend[g];
        ++done;
    }
    signal_all();
    noc_async_read_set_trid(0, RNOC);
    noc_async_write_barrier(WNOC);
    noc_async_atomic_barrier(WNOC);
    const uint32_t t1 = wall();
    st[0] = t0;
    st[1] = t1;
    st[2] = 0;
    st[3] = id + 1;
}
