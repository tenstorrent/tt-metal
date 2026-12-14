// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Consumer (test_xrd, a row-4 tilize core): waits for each 32-row block's counter (CNT + 16 (k % NBLK)) to reach 32,
// XORs the first word of the block's 32 pieces into a checksum, clears the counter and writes its consumed block count
// k + 1 to every reader's credit word CRED + 16 id, on CNOC.
// CT: 0 NBLKS, 1 NBLK, 2 CNT, 3 RING, 4 R, 5 PIECE, 6 NREAD, 7 CRED, 8 CNOC, 9 ST, 10 OFF (1: readers do not
//     forward; exit at once)
// RT: 0 id, 1 .. 1 + NREAD reader NoC xy (x | y << 16)
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t NBLKS = get_compile_time_arg_val(0);
    constexpr uint32_t NBLK = get_compile_time_arg_val(1);
    constexpr uint32_t CNT = get_compile_time_arg_val(2);
    constexpr uint32_t RING = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4);
    constexpr uint32_t PIECE = get_compile_time_arg_val(5);
    constexpr uint32_t NREAD = get_compile_time_arg_val(6);
    constexpr uint32_t CRED = get_compile_time_arg_val(7);
    constexpr uint8_t CNOC = get_compile_time_arg_val(8);
    constexpr uint32_t ST = get_compile_time_arg_val(9);
    if constexpr (get_compile_time_arg_val(10) == 1) {
        return;
    }
    const uint32_t id = get_arg_val<uint32_t>(0);
    uint32_t rxy[NREAD];
    for (uint32_t j = 0; j < NREAD; ++j) {
        rxy[j] = get_arg_val<uint32_t>(1 + j);
    }
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ST);
    uint32_t chk = 0;
    const uint32_t t0 = wall();
    for (uint32_t k = 0; k < NBLKS; ++k) {
        volatile tt_l1_ptr uint32_t* c = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(CNT + (k % NBLK) * 16);
        while (*c < 32) {
        }
        for (uint32_t r = 0; r < 32; ++r) {
            chk ^= *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(RING + ((k * 32 + r) % R) * PIECE);
        }
        *c = 0;
        for (uint32_t j = 0; j < NREAD; ++j) {
            noc_inline_dw_write(get_noc_addr(rxy[j] & 0xFFFF, rxy[j] >> 16, CRED + id * 16, CNOC), k + 1, 0xF, CNOC);
        }
    }
    noc_async_write_barrier(CNOC);
    const uint32_t t1 = wall();
    st[0] = t0;
    st[1] = t1;
    st[2] = chk;
    st[3] = 0x10000 + id + 1;
}
