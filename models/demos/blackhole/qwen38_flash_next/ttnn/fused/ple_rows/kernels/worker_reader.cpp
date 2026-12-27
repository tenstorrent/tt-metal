// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_rows worker j, NCRISC: the residual rows of its tile column, its gammas and taps, the history rows that the
// convolution's taps read, then its weights, DEPTH blocks in flight.  Compile-time args: accessors (residual, constants,
// history, weights, ones).  Runtime args: 0 j, 1-5 those addresses, 6-7 hub NoC, 8 the hub's started count.

#include "api/dataflow/dataflow_api.h"
#include "ple_rows.h"

using namespace ple_rows;

constexpr auto residual_args = TensorAccessorArgs<0>();
constexpr auto constant_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();
constexpr auto history_args = TensorAccessorArgs<constant_args.next_compile_time_args_offset()>();
constexpr auto weight_args = TensorAccessorArgs<history_args.next_compile_time_args_offset()>();
constexpr auto ones_args = TensorAccessorArgs<weight_args.next_compile_time_args_offset()>();

void kernel_main() {
    const uint32_t j = get_arg_val<uint32_t>(0);
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(1));
    const auto constants = TensorAccessor(constant_args, get_arg_val<uint32_t>(2));
    const auto history = TensorAccessor(history_args, get_arg_val<uint32_t>(3));
    const auto weights = TensorAccessor(weight_args, get_arg_val<uint32_t>(4));
    const auto ones = TensorAccessor(ones_args, get_arg_val<uint32_t>(5));
    noc_semaphore_inc(
        get_noc_addr(get_arg_val<uint32_t>(6), get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)), 1);

    constexpr uint32_t SMALL = 15;  // the transaction id of everything but the weights
    noc_async_read_set_trid(SMALL);
    const uint32_t x = get_write_ptr(CB_X), scratch = get_write_ptr(CB_SCRATCH), slots = get_write_ptr(CB_SLOT);
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        const uint64_t page = residual.get_noc_addr(b * WORKERS + j);
        noc_async_read(page, x + b * S16, HALF16);
        noc_async_read(page + FACE16, x + b * S16 + HALF16, HALF16);
    }
    noc_async_read(constants.get_noc_addr(j), get_write_ptr(CB_G), BRANCHES * S32);
    noc_async_read(constants.get_noc_addr(j, BRANCHES * S32), get_write_ptr(CB_C), BRANCHES * S32);
    noc_async_read(constants.get_noc_addr(j, 2 * BRANCHES * S32), get_write_ptr(CB_T), TAPS * BRANCHES * S16);
    noc_async_read(ones.get_noc_addr(0), get_write_ptr(CB_ONE), T16);
    for (uint32_t n = 0; n < HISTORY; ++n) {  // row n of the history: the branches are its tile's rows
        const uint64_t page = history.get_noc_addr(n * WORKERS + j);
        noc_async_read(page, scratch + n * S16, HALF16);
        noc_async_read(page + FACE16, scratch + n * S16 + HALF16, HALF16);
    }

    cb_reserve_back(CB_W, DEPTH * BLOCK);
    const uint32_t weight_l1 = get_write_ptr(CB_W);
    const auto block = [&](uint32_t i) {
        noc_async_read_set_trid(1 + i % DEPTH);
        const uint32_t to = weight_l1 + i % DEPTH * BLOCK * T16;
        for (uint32_t run = 0; run < BANKS; ++run) {
            const uint32_t bank = (run + j) % BANKS;
            noc_async_read(
                weights.get_noc_addr((j * BLOCKS + i) * BLOCK + bank), to + bank * RUN * T16, RUN * T16);
        }
    };
    for (uint32_t i = 0; i < DEPTH; ++i) {
        block(i);
    }
    noc_async_read_barrier_with_trid(SMALL);
    invalidate_l1_cache();
    cb_reserve_back(CB_X, BRANCHES);
    cb_push_back(CB_X, BRANCHES);
    cb_reserve_back(CB_G, BRANCHES);
    cb_push_back(CB_G, BRANCHES);
    cb_reserve_back(CB_C, BRANCHES);
    cb_push_back(CB_C, BRANCHES);
    cb_reserve_back(CB_T, TAPS * BRANCHES);
    cb_push_back(CB_T, TAPS * BRANCHES);
    cb_reserve_back(CB_ONE, 1);
    cb_push_back(CB_ONE, 1);
    // tap t of row r reads window row r + t x DILATION: the history's first HISTORY rows, then this pass's (the writer's)
    volatile tt_l1_ptr uint32_t* from = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    volatile tt_l1_ptr uint32_t* to = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(slots);
    for (uint32_t t = 0; t + 1 < TAPS; ++t) {
        for (uint32_t r = 0; r < ROWS && r + t * DILATION < HISTORY; ++r) {
            for (uint32_t b = 0; b < BRANCHES; ++b) {
                for (uint32_t face = 0; face < 2; ++face) {
                    const uint32_t in = ((r + t * DILATION) * S16 + face * HALF16 + b * ROW16) / 4;
                    const uint32_t out = ((t * BRANCHES + b) * S16 + face * HALF16 + r * ROW16) / 4;
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < ROW16 / 4; ++w) {
                        to[out + w] = from[in + w];
                    }
                }
            }
        }
    }
    invalidate_l1_cache();
    cb_reserve_back(CB_NORM_ROWS, 1);  // the writer adds this pass's row
    cb_push_back(CB_NORM_ROWS, 1);

    for (uint32_t i = 0; i < BLOCKS; ++i) {
        noc_async_read_barrier_with_trid(1 + i % DEPTH);
        cb_push_back(CB_W, BLOCK);
        if (i + DEPTH < BLOCKS) {
            cb_reserve_back(CB_W, DEPTH * BLOCK);
            block(i + DEPTH);
        }
    }
    noc_async_read_set_trid(0);
    noc_async_atomic_barrier();
}
