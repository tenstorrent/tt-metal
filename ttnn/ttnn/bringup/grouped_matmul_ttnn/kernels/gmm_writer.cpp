// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.bringup.grouped_matmul writer (NCRISC, NoC 1): the core's MT x PN output tiles -> y[g, m, n0 + j].
// compile-time args: MT, NT, PN, CB_OUT, OUT_TB, y accessor; common args: y address; per-core args: g, n0
// (GMM_ROWS: the first per-core arg is the core's output row base, g MT + its first row tile in the group)
// GMM_WSPLIT (with GMM_ROWS): this RISC also feeds CB_IN1, so the weight path runs beside the reader's x path (on the
// other
//   RISC and NoC): per K block the column's first-row core reads its [BW x PN] weight block and multicasts it down the
//   column (W_READY / W_VALID, semaphores 2 / 3; the rectangle comes end first: NoC 1 walks the grid the other way);
//   the other cores credit it once their slot is reserved and wait for VALID. Every wait bounded.
//   + compile-time args after the y accessor: KT, BW, PNX, CB_IN1, IN1_TB, R, w accessor; + common arg: w address;
//   + per-core args: w_sender, wmc_x0, wmc_y0, wmc_x1, wmc_y1, w_sender_x, w_sender_y, w_row0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

#ifdef GMM_WSPLIT
constexpr uint32_t WAIT_LIMIT = 1u << 26;

FORCE_INLINE void wait_ge(volatile tt_l1_ptr uint32_t* p, uint32_t v) {
    for (uint32_t i = 0; i < WAIT_LIMIT; ++i) {
        invalidate_l1_cache();
        if (*p >= v) {
            return;
        }
    }
}
#endif

void kernel_main() {
    constexpr uint32_t MT = get_compile_time_arg_val(0);
    constexpr uint32_t NT = get_compile_time_arg_val(1);
    constexpr uint32_t PN = get_compile_time_arg_val(2);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(3);
    constexpr uint32_t OUT_TB = get_compile_time_arg_val(4);
    constexpr auto y_args = TensorAccessorArgs<5>();
    const uint32_t y_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g = get_arg_val<uint32_t>(0);
    const uint32_t n0 = get_arg_val<uint32_t>(1);
    const auto ya = TensorAccessor(y_args, y_addr, OUT_TB);
#ifdef GMM_WSPLIT
    {
        constexpr uint32_t KT = get_compile_time_arg_val(y_args.next_compile_time_args_offset());
        constexpr uint32_t BW = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 1);
        constexpr uint32_t PNX = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 2);
        constexpr uint32_t CB_IN1 = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 3);
        constexpr uint32_t IN1_TB = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 4);
        constexpr uint32_t R = get_compile_time_arg_val(y_args.next_compile_time_args_offset() + 5);
        constexpr auto w_args = TensorAccessorArgs<y_args.next_compile_time_args_offset() + 6>();
        constexpr uint32_t NBLK = KT / BW;
        constexpr uint32_t IN1_PAGES = BW * PNX;
        constexpr uint32_t IN1_BLOCK = IN1_PAGES * IN1_TB;
        const auto wa = TensorAccessor(w_args, get_common_arg_val<uint32_t>(1), IN1_TB);
        const bool w_sender = get_arg_val<uint32_t>(2) != 0;
        const uint32_t wmc_x0 = get_arg_val<uint32_t>(3);
        const uint32_t wmc_y0 = get_arg_val<uint32_t>(4);
        const uint32_t wmc_x1 = get_arg_val<uint32_t>(5);
        const uint32_t wmc_y1 = get_arg_val<uint32_t>(6);
        const uint32_t w_sender_x = get_arg_val<uint32_t>(7);
        const uint32_t w_sender_y = get_arg_val<uint32_t>(8);
        const uint32_t w_row0 = get_arg_val<uint32_t>(9);
        const uint32_t w_ready_addr = get_semaphore(2);
        const uint32_t w_valid_addr = get_semaphore(3);
        volatile tt_l1_ptr uint32_t* w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_ready_addr);
        volatile tt_l1_ptr uint32_t* w_valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_valid_addr);
        if (w_sender) {
            *w_valid = 1;  // (the source word of the W_VALID multicast)
        }
        for (uint32_t kb = 0; kb < NBLK; ++kb) {
            cb_reserve_back(CB_IN1, IN1_PAGES);
            const uint32_t b = get_write_ptr(CB_IN1);
            if (w_sender) {
                for (uint32_t k = 0; k < BW; ++k) {
                    const uint32_t p0 = w_row0 + (kb * BW + k) * NT;
                    for (uint32_t j = 0; j < PN; ++j) {
                        noc_async_read(wa.get_noc_addr(p0 + j), b + (k * PNX + j) * IN1_TB, IN1_TB);
                    }
                }
                noc_async_read_barrier();
                wait_ge(w_ready, R - 1);
                noc_semaphore_set(w_ready, 0);
                noc_async_write_multicast(
                    b, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, b), IN1_BLOCK, R - 1);
                noc_semaphore_set_multicast(
                    w_valid_addr, get_noc_multicast_addr(wmc_x0, wmc_y0, wmc_x1, wmc_y1, w_valid_addr), R - 1);
            } else {
                noc_semaphore_set(w_valid, 0);
                noc_semaphore_inc(get_noc_addr(w_sender_x, w_sender_y, w_ready_addr), 1);
                wait_ge(w_valid, 1);
            }
            cb_push_back(CB_IN1, IN1_PAGES);
        }
    }
#endif
    cb_wait_front(CB_OUT, MT * PN);
    uint32_t l1 = get_read_ptr(CB_OUT);
    for (uint32_t m = 0; m < MT; ++m) {
#ifdef GMM_ROWS
        const uint32_t p0 = (g + m) * NT + n0;
#else
        const uint32_t p0 = (g * MT + m) * NT + n0;
#endif
        for (uint32_t j = 0; j < PN; ++j) {
            noc_async_write(l1, ya.get_noc_addr(p0 + j), OUT_TB);
            l1 += OUT_TB;
        }
    }
    noc_async_write_barrier();
#ifdef GMM_WSPLIT
    noc_async_atomic_barrier();
#endif
    cb_pop_front(CB_OUT, MT * PN);
}
