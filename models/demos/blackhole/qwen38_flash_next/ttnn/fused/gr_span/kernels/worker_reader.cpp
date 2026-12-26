// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span worker j, NCRISC: the worker's weight run from every bank, the residual and gamma tiles of column j, the
// previous read's injection, then the pieces that arrive per stage: the four ranks' block slices (pulled from the hub),
// recip, and as a reducer the workers' partial pieces and the four ranks' reduced partials; last the low-rank tiles.
// Compile-time args: accessors (residual, gamma, injection, constants, weights).
// Runtime args: 0 j, 1 residual, 2 gamma, 3 injection, 4 constants, 5-6 hub NoC, 7 the landing slots on the hub,
//   8 slot stride, 9 slot half (one parity), 10 the call counter on the hub,
//   11 the started count on the hub, 12 weights, 13.. the Preload.

#include "api/dataflow/dataflow_api.h"
#include "gr_span.h"

using namespace gr_span;

constexpr auto res_args = TensorAccessorArgs<0>();
constexpr auto gamma_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
constexpr auto inj_args = TensorAccessorArgs<gamma_args.next_compile_time_args_offset()>();
constexpr auto const_args = TensorAccessorArgs<inj_args.next_compile_time_args_offset()>();
constexpr auto w_args = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();
// two transaction ids, so that the small reads can be waited for under the weights'; id 0's outstanding count is not
// usable (earlier programs on the core may have left it nonzero)
constexpr uint32_t WEIGHT_TRID = 1, SMALL_TRID = 2;
constexpr uint32_t WEIGHTS_AFTER = 0 * 1350;  // cycles: behind the small reads, long before the weights are used

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE volatile tt_l1_ptr uint16_t* halves(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint16_t*>(addr);
}

void kernel_main() {
    const uint32_t began = get_timestamp_32b();
    GR_SPAN_MARKS;
    GR_SPAN_MARK(0);
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t hx = get_arg_val<uint32_t>(5), hy = get_arg_val<uint32_t>(6);
    const uint32_t slots = get_arg_val<uint32_t>(7);
    const uint32_t stride = get_arg_val<uint32_t>(8), half = get_arg_val<uint32_t>(9);
    const bool reducer = j < REDUCERS;
    noc_semaphore_inc(get_noc_addr(hx, hy, get_arg_val<uint32_t>(11)), 1);  // this core runs the program

    const auto res = TensorAccessor(res_args, get_arg_val<uint32_t>(1));
    const auto gamma = TensorAccessor(gamma_args, get_arg_val<uint32_t>(2));
    const auto inj = TensorAccessor(inj_args, get_arg_val<uint32_t>(3));
    cb_reserve_back(CB_X, BRANCHES);
    cb_reserve_back(CB_GAMMA, BRANCHES);
    cb_reserve_back(CB_INJ, BRANCHES);
    const uint32_t x_l1 = get_write_ptr(CB_X), g_l1 = get_write_ptr(CB_GAMMA), inj_l1 = get_write_ptr(CB_INJ);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    noc_async_read_set_trid(SMALL_TRID);
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        const uint64_t x = res.get_noc_addr(b * WORKERS + j), g = gamma.get_noc_addr(b * WORKERS + j);
        noc_async_read(x, x_l1 + b * PIECE16, HALF16);
        noc_async_read(x + FACE16, x_l1 + b * PIECE16 + HALF16, HALF16);
        noc_async_read(g, g_l1 + b * PIECE32, HALF32);
        noc_async_read(g + FACE32, g_l1 + b * PIECE32 + HALF32, HALF32);
    }
    noc_async_read(inj.get_noc_addr(0), scratch, ROWS * 32);
    // the hub's call number picks the parity half of this program's rounds (it moves on at the end of the program only)
    noc_async_read(get_noc_addr(hx, hy, get_arg_val<uint32_t>(10)), scratch + CALL_AT, 16);
    {
        cb_reserve_back(CB_ONE, 1);
        const auto constants = TensorAccessor(const_args, get_arg_val<uint32_t>(4));
        noc_async_read(constants.get_noc_addr(PAGE_ONES), get_write_ptr(CB_ONE), T16);
    }
    noc_async_read_barrier_with_trid(SMALL_TRID);
    noc_async_atomic_barrier();
    invalidate_l1_cache();
    // injection row r, branch b -> column 0 of tile b, row r (the column the multiply broadcasts)
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        for (uint32_t r = 0; r < ROWS; ++r) {
            halves(inj_l1 + b * PIECE16)[r * 16] = halves(scratch)[r * 16 + b];
        }
    }
    const uint32_t call = words(scratch + CALL_AT)[0];
    const uint32_t slices = slots + (call & 1) * half;
    const uint32_t partials = slices;  // two rounds later: the same parity
    cb_push_back(CB_X, BRANCHES);
    cb_push_back(CB_GAMMA, BRANCHES);
    cb_push_back(CB_INJ, BRANCHES);
    cb_push_back(CB_ONE, 1);

    GR_SPAN_MARK(1);
    // Every worker's small reads first: another one's weights would queue in front of them.
    while (get_timestamp_32b() - began < WEIGHTS_AFTER) {
    }
    // the weights land while the first round and the statistics run (this NoC carries no fabric or worker writes: the
    // reads fill the links of the DRAM banks' rows)
    {
        const auto w = TensorAccessor(w_args, get_arg_val<uint32_t>(12));
        cb_reserve_back(CB_W, WEIGHT_TILES);
#if defined(GR_SPAN_HELD)  // the program before read the first runs already
        const uint32_t held = words(GR_SPAN_HELD)[0];
#else
        constexpr uint32_t held = 0;
#endif
        const uint32_t l1 = get_write_ptr(CB_W);
        noc_async_read_set_trid(WEIGHT_TRID);
        for (uint32_t k = held; k < DRAM_BANKS; ++k) {
            noc_async_read(w.get_noc_addr(j * WEIGHT_TILES + k), l1 + k * BANK_RUN * T8, BANK_RUN * T8);
        }
        noc_async_read_set_trid(SMALL_TRID);
    }
    volatile tt_l1_ptr uint32_t* flag = words(get_semaphore(SEM_FLAG));
    noc_semaphore_wait_min(flag, 1);
    GR_SPAN_MARK(2);
    cb_reserve_back(CB_P, DEVICES);
    const uint32_t p_l1 = get_write_ptr(CB_P);
    for (uint32_t q = 0; q < DEVICES; ++q) {
        noc_async_read(get_noc_addr(hx, hy, slices + q * stride + j * PIECE16), p_l1 + q * PIECE16, PIECE16);
    }
    noc_async_read_barrier_with_trid(SMALL_TRID);
    cb_push_back(CB_P, DEVICES);

    GR_SPAN_MARK(3);
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
    cb_push_back(CB_W, WEIGHT_TILES);
    noc_async_read_set_trid(WEIGHT_TRID);
    Preload(13).start();
    noc_async_read_set_trid(SMALL_TRID);
    GR_SPAN_MARK(9);
    noc_semaphore_wait_min(flag, 2);
    GR_SPAN_MARK(4);
    invalidate_l1_cache();
    cb_reserve_back(CB_RECIP, BRANCHES);
    {
        const uint32_t recip = get_write_ptr(CB_RECIP);
        volatile tt_l1_ptr uint32_t* in = words(get_write_ptr(CB_LAND_RECIP));
        for (uint32_t b = 0; b < BRANCHES; ++b) {
            volatile tt_l1_ptr uint32_t* tile = words(recip + b * PIECE32);
            for (uint32_t r = 0; r < ROWS; ++r) {
                tile[r * 16] = in[r * BRANCHES + b];
            }
        }
    }
    invalidate_l1_cache();
    cb_push_back(CB_RECIP, BRANCHES);

    if (reducer) {
        cb_reserve_back(CB_LAND_PIECES, WORKERS);
        noc_semaphore_wait_min(words(get_semaphore(SEM_PIECES)), WORKERS);
        cb_push_back(CB_LAND_PIECES, WORKERS);
        GR_SPAN_MARK(5);

        noc_semaphore_wait_min(flag, 3);
        GR_SPAN_MARK(6);
        cb_reserve_back(CB_Q, DEVICES);
        const uint32_t q_l1 = get_write_ptr(CB_Q);
        for (uint32_t q = 0; q < DEVICES; ++q) {
            const uint64_t src = get_noc_addr(hx, hy, partials + q * stride + j * PIECE32);
            if (j < RANK_TILES) {
                noc_async_read(src, q_l1 + q * PIECE32, PIECE32);
            } else {
                for (uint32_t r = 0; r < ROWS; ++r) {
                    noc_async_read(src + r * BRANCHES * 4, q_l1 + q * PIECE32 + r * 64, BRANCHES * 4);
                }
            }
        }
        noc_async_read_barrier_with_trid(SMALL_TRID);
        cb_push_back(CB_Q, DEVICES);
        GR_SPAN_MARK(7);
    }
    cb_reserve_back(CB_LAND_LR, RANK_TILES);
    noc_semaphore_wait_min(flag, 4);
    cb_push_back(CB_LAND_LR, RANK_TILES);
    GR_SPAN_MARK(8);
    GR_SPAN_FLUSH(2 * j, scratch + CALL_AT + 64);
    noc_async_read_set_trid(0);
    noc_async_read_barrier();
}
