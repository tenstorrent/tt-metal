// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// One-bank DRAM read/write interference microbench (test_dram_rw.py). A reader core reads, a writer core writes,
// pages of PB bytes in ONE DRAM bank (bank-local page p of bank BANK = interleaved page BANK + p * NUM_DRAM_BANKS),
// in a window of WIN pages starting at bank-local page OFF.
//
// MODE 0 (alone): NPAGES reads (or writes) of pages OFF + i % WIN, all issued back to back, one barrier at the end.
// MODE 1 (uncoordinated): the reader as MODE 0, then it sets the writer's stop word; the writer writes pages
//   OFF + i % WIN back to back until the stop word is set (so it runs for the reader's whole span).
// MODE 2 (coordinated ring): the window is S = WIN / C slots of C pages. The writer fills chunk j into slot j % S,
//   waits for its acks (transaction id per chunk, NT chunks in flight), then bumps the reader's ready count; the
//   reader waits for chunk j ready, reads it (NT chunks in flight), then bumps the writer's credit count. The writer
//   reuses a slot only once the reader has credited it. NPAGES / C chunks. The reader's OFF may differ from the
//   writer's (same handshake, other addresses: the control).
//
// CT: 0 ROLE (0 reader, 1 writer), 1 PB, 2 BANK, 3 OFF, 4 WIN, 5 NPAGES, 6 MODE, 7 L1 buffer, 8 -,
//     9 C (pages a chunk), 10 DRAM base (CT 8 unused)
// RT: 0 peer NoC x, 1 peer NoC y (MODE 1 / 2), 2 state words (L1, zeroed by the host before each run)
// State words (uint32, per core): [0] start [1] end [2] pages done [4] incoming count (ready / credits) [8] stop
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t ROLE = get_compile_time_arg_val(0);
    constexpr uint32_t PB = get_compile_time_arg_val(1);
    constexpr uint32_t BANK = get_compile_time_arg_val(2);
    constexpr uint32_t OFF = get_compile_time_arg_val(3);
    constexpr uint32_t WIN = get_compile_time_arg_val(4);
    constexpr uint32_t NPAGES = get_compile_time_arg_val(5);
    constexpr uint32_t MODE = get_compile_time_arg_val(6);
    constexpr uint32_t buf = get_compile_time_arg_val(7);
    const uint32_t stw = get_arg_val<uint32_t>(2);
    constexpr uint32_t C = get_compile_time_arg_val(9);
    constexpr uint32_t dram_base = get_compile_time_arg_val(10);
    constexpr uint32_t S = WIN / C;
    constexpr uint32_t NT = 4;  // chunks in flight (transaction ids 1..NT)
    constexpr bool READER = ROLE == 0;
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stw);
    const InterleavedAddrGen<true> dram{.bank_base_address = dram_base, .page_size = PB};
    auto page = [&](uint32_t p) { return get_noc_addr(BANK + p * NUM_DRAM_BANKS, dram); };
    const uint64_t peer_cnt = get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), stw + 4 * 4);
    const uint64_t peer_stop = get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), stw + 8 * 4);
    uint32_t done = 0;

    const uint32_t t0 = wall();
    if constexpr (MODE == 2) {
        constexpr uint32_t NCH = NPAGES / C;
        auto issue = [&](uint32_t j) {
            const uint32_t slot = j % S;
            const uint32_t trid = 1 + j % NT;
            if constexpr (READER) {
                noc_async_read_set_trid(trid);
                for (uint32_t k = 0; k < C; ++k) {
                    noc_async_read(page(OFF + slot * C + k), buf + ((j % NT) * C + k) * PB, PB);
                }
                noc_async_read_set_trid(0);
            } else {
                for (uint32_t k = 0; k < C; ++k) {
                    noc_async_write_one_packet_with_trid(buf + k * PB, page(OFF + slot * C + k), PB, trid);
                }
            }
        };
        auto retire = [&](uint32_t k) {  // chunk k landed: hand it over
            if constexpr (READER) {
                noc_async_read_barrier_with_trid(1 + k % NT);
            } else {
                noc_async_write_barrier_with_trid(1 + k % NT);
            }
            noc_semaphore_inc(peer_cnt, 1);
        };
        for (uint32_t j = 0; j < NCH; ++j) {
            if constexpr (READER) {
                while (st[4] <= j) {  // chunk j written
                    invalidate_l1_cache();
                }
            } else {
                while (j >= st[4] + S) {  // slot j % S read
                    invalidate_l1_cache();
                }
            }
            issue(j);
            if (j + 1 >= NT) {
                retire(j + 1 - NT);
            }
        }
        for (uint32_t k = NCH >= NT - 1 ? NCH - (NT - 1) : 0; k < NCH; ++k) {
            retire(k);
        }
        done = NCH * C;
        noc_async_atomic_barrier();
    } else if constexpr (READER) {
        for (uint32_t i = 0; i < NPAGES; ++i) {
            noc_async_read(page(OFF + i % WIN), buf, PB);
        }
        noc_async_read_barrier();
        done = NPAGES;
    } else if constexpr (MODE == 0) {
        for (uint32_t i = 0; i < NPAGES; ++i) {
            noc_async_write<PB>(buf, page(OFF + i % WIN), PB);
        }
        noc_async_write_barrier();
        done = NPAGES;
    } else {
        while (true) {
            for (uint32_t k = 0; k < 16; ++k, ++done) {
                noc_async_write<PB>(buf, page(OFF + done % WIN), PB);
            }
            invalidate_l1_cache();
            if (st[8]) {
                break;
            }
        }
        noc_async_write_barrier();
    }
    const uint32_t t1 = wall();
    if constexpr (READER && MODE == 1) {
        noc_semaphore_inc(peer_stop, 1);
        noc_async_atomic_barrier();
    }
    st[0] = t0;
    st[1] = t1;
    st[2] = done;
}
