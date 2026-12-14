// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Direct gather (test_xrd baseline, the stream's row-4 cores today): consumer piece c of each of its group's rows,
// PIECE bytes at offset c PIECE of the row's page, from the interleaved x on RNOC, at most INFL in flight; XORs each
// piece's first word into a checksum.
// BSEL: x holds two copies, token t's row at page 8 (t / 4) + t % 4 (banks 0-3) and that + 4 (banks 4-7); the core
// reads the copy at offset OFF (0 or 4).
// CT: 0 PB, 1 PIECE, 2 XB, 3 INFL, 4 RNOC, 5 LIST, 6 BUF, 7 ST, 8 BSEL
// RT: 0 rows, 1 piece c, 2 id, 3 OFF
#include "api/dataflow/dataflow_api.h"

FORCE_INLINE uint32_t wall() { return *reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }

void kernel_main() {
    constexpr uint32_t PB = get_compile_time_arg_val(0);
    constexpr uint32_t PIECE = get_compile_time_arg_val(1);
    constexpr uint32_t XB = get_compile_time_arg_val(2);
    constexpr uint32_t INFL = get_compile_time_arg_val(3);
    constexpr uint8_t RNOC = get_compile_time_arg_val(4);
    constexpr uint32_t LIST = get_compile_time_arg_val(5);
    constexpr uint32_t BUF = get_compile_time_arg_val(6);
    constexpr uint32_t ST = get_compile_time_arg_val(7);
    constexpr bool BSEL = get_compile_time_arg_val(8) == 1;
    static_assert(INFL >= 1 && INFL <= 15);
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t c = get_arg_val<uint32_t>(1);
    const uint32_t id = get_arg_val<uint32_t>(2);
    const uint32_t off = get_arg_val<uint32_t>(3);
    const InterleavedAddrGen<true> xg{.bank_base_address = XB, .page_size = PB};
    volatile tt_l1_ptr uint32_t* list = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(LIST);
    volatile tt_l1_ptr uint32_t* st = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ST);
    uint32_t chk = 0;
    const uint32_t t0 = wall();
    uint32_t issued = 0, done = 0;
    while (done < n) {
        while (issued < n && issued - done < INFL) {
            const uint32_t slot = issued % INFL;
            noc_async_read_set_trid(1 + slot, RNOC);
            const uint32_t t = list[issued];
            const uint32_t page = BSEL ? 8 * (t / 4) + off + t % 4 : t;
            noc_async_read(xg.get_noc_addr(page, c * PIECE, RNOC), BUF + slot * PIECE, PIECE, RNOC);
            ++issued;
        }
        const uint32_t slot = done % INFL;
        while (!ncrisc_noc_read_with_transaction_id_flushed(RNOC, 1 + slot)) {
        }
        chk ^= *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(BUF + slot * PIECE);
        ++done;
    }
    noc_async_read_set_trid(0, RNOC);
    const uint32_t t1 = wall();
    st[0] = t0;
    st[1] = t1;
    st[2] = chk;
    st[3] = 0x10000 + id + 1;
}
