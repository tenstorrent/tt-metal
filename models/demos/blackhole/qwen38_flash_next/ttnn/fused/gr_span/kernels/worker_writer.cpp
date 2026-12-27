// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gr_span worker j, BRISC: x^2 row sums to the hub, partial pieces to the reducers, as reducer c the device's partial
// to the hub and the low-rank tile to the hub, which multicasts them, then the worker's hidden piece to the hub; last
// the new residual rows back into the residual tensor and (c = 10) the new injection to its. Compile-time args: 0 the
// output tensor's rows past the valid ones are zeroed here, 1 the output is this device's slice:
//   the hidden piece goes into its page, not to the hub, accessors (residual, injection, output).
// Runtime args: 0 j, 1 output, 2 residual, 3 new injection, 4-5 hub NoC, 6 slot base, 7 slot stride, 8 slot half,
//   9 the hub's call counter, 10 rank, 11.. the reducers' NoC (x, y).

#include "api/dataflow/dataflow_api.h"
#include "gr_span.h"
#include "../../kernels/settle.h"

using namespace gr_span;

constexpr bool zero_out = get_compile_time_arg_val(0) != 0, local_out = get_compile_time_arg_val(1) != 0;
constexpr auto res_args = TensorAccessorArgs<2>();
constexpr auto inj_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
constexpr auto out_args = TensorAccessorArgs<inj_args.next_compile_time_args_offset()>();

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

void kernel_main() {
    GR_SPAN_MARKS;
    GR_SPAN_MARK(0);
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t hx = get_arg_val<uint32_t>(4), hy = get_arg_val<uint32_t>(5);
    const uint32_t stride = get_arg_val<uint32_t>(7), half = get_arg_val<uint32_t>(8);
    const uint32_t rank = get_arg_val<uint32_t>(10);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH) + WRITER_AT;
    const uint32_t pieces = get_write_ptr(CB_LAND_PIECES), land_lr = get_write_ptr(CB_LAND_LR);
    const uint64_t count = get_noc_addr(hx, hy, get_semaphore(SEM_COUNT));

    noc_async_read(get_noc_addr(hx, hy, get_arg_val<uint32_t>(9)), scratch, 16);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t call = words(scratch)[0];
    // this device's landing slot of round i of this program
    const uint32_t base = get_arg_val<uint32_t>(6) + rank * stride;
    const auto slot = [&](uint32_t i) { return base + ((call + i) & 1) * half; };

    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(1));
    // a whole output tile: this worker's column of each rank's rows starts as zeros past the valid ones
    if constexpr (zero_out) {
        constexpr uint32_t rest = FACE16 - HALF16;
        const uint32_t zeros = get_write_ptr(CB_SCRATCH) + ZEROS_AT;
        for (uint32_t w = 0; w < 2 * FACE16 / 4; ++w) {
            words(zeros)[w] = 0;
        }
        settle(zeros + 2 * FACE16 - 4);
        for (uint32_t q = 0; q < (local_out ? 1 : DEVICES); ++q) {
            const uint64_t page = out.get_noc_addr(q * WORKERS + j);
            if constexpr (rest != 0) {
                noc_async_write(zeros, page + HALF16, rest);
                noc_async_write(zeros, page + FACE16 + HALF16, rest);
            }
            noc_async_write(zeros, page + 2 * FACE16, 2 * FACE16);
        }
    }

    // column 0 of tile b holds the rows' sums of squares
    cb_wait_front(CB_SUMS, BRANCHES);
    GR_SPAN_MARK(3);
    {
        const uint32_t sums = get_read_ptr(CB_SUMS);
        volatile tt_l1_ptr uint32_t* out = words(scratch);
        invalidate_l1_cache();
        for (uint32_t b = 0; b < BRANCHES; ++b) {
            volatile tt_l1_ptr uint32_t* tile = words(sums + b * PIECE32);
            for (uint32_t r = 0; r < ROWS; ++r) {
                out[r * BRANCHES + b] = tile[r * 16];
            }
        }
        settle(scratch + (ROWS * BRANCHES - 1) * 4);
        for (uint32_t h = 0; h < STAT_RUNS; ++h) {
            noc_async_write(
                scratch + h * STAT_RUN, get_noc_addr(hx, hy, slot(1) + (h * WORKERS + j) * STAT_RUN), STAT_RUN);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(count, 1);
    }
    cb_pop_front(CB_SUMS, BRANCHES);
    GR_SPAN_MARK(4);
    // this worker's tile among each reducer's landing tiles
    const uint32_t at = pieces + j * PIECE32;
    for (uint32_t g = 0; g < GROUPS; ++g) {
        const uint32_t n = g + 1 < GROUPS ? 4 : REDUCERS - 4 * (GROUPS - 1);
        cb_wait_front(CB_PART, n);
        GR_SPAN_MARK(5 + g);
        const uint32_t rd = get_read_ptr(CB_PART);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t c = 4 * g + i;
            const uint32_t x = get_arg_val<uint32_t>(11 + 2 * c), y = get_arg_val<uint32_t>(12 + 2 * c);
            noc_async_write(rd + i * PIECE32, get_noc_addr(x, y, at), PIECE32);
        }
        noc_async_write_barrier();
        cb_pop_front(CB_PART, n);
        const uint32_t arrived = get_semaphore(SEM_PIECES);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t c = 4 * g + i;
            noc_semaphore_inc(
                get_noc_addr(get_arg_val<uint32_t>(11 + 2 * c), get_arg_val<uint32_t>(12 + 2 * c), arrived), 1);
        }
    }

    GR_SPAN_MARK(8);
    uint32_t new_injection = 0;
    if (j < REDUCERS) {
        cb_wait_front(CB_RED, 1);
        GR_SPAN_MARK(9);
        uint32_t rd = get_read_ptr(CB_RED);
        const uint64_t dst = get_noc_addr(hx, hy, slot(2) + j * PIECE32);
        if (j < RANK_TILES) {
            noc_async_write(rd, dst, PIECE32);
        } else {
            for (uint32_t r = 0; r < ROWS; ++r) {
                noc_async_write(rd + r * 64, dst + r * BRANCHES * 4, BRANCHES * 4);
            }
        }
        noc_async_write_barrier();
        noc_semaphore_inc(count, 1);
        cb_pop_front(CB_RED, 1);

        cb_wait_front(CB_LR_OUT, 1);
        GR_SPAN_MARK(10);
        rd = get_read_ptr(CB_LR_OUT);
        if (j < RANK_TILES) {
            noc_async_write(rd, get_noc_addr(hx, hy, land_lr + j * PIECE16), PIECE16);
            noc_async_write_barrier();
            noc_semaphore_inc(count, 1);
        } else {
            new_injection = rd;
        }
        cb_pop_front(CB_LR_OUT, 1);  // its only tile: it stays
        GR_SPAN_MARK(11);
    }

    cb_wait_front(CB_H, 1);
    GR_SPAN_MARK(12);
    {
        const uint32_t rd = get_read_ptr(CB_H);
        if constexpr (local_out) {
            const uint64_t page = out.get_noc_addr(j);
            noc_async_write(rd, page, HALF16);
            noc_async_write(rd + HALF16, page + FACE16, HALF16);
        } else {
            noc_async_write(rd, get_noc_addr(hx, hy, slot(3) + j * PIECE16), PIECE16);
            noc_async_write_barrier();
            noc_semaphore_inc(count, 1);
        }
    }
    cb_pop_front(CB_H, 1);
    // To DRAM last: the barriers above must not wait for writes that queue behind the next program's weights.
    // The new residual rows, in place (rows past the valid ones keep the tensor's zeros)
    const auto res = TensorAccessor(res_args, get_arg_val<uint32_t>(2));
    const uint32_t xnew = get_write_ptr(CB_XNEW);
    cb_wait_front(CB_XTOK, 1);
    GR_SPAN_MARK(2);
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        const uint64_t dst = res.get_noc_addr(b * WORKERS + j);
        noc_async_write(xnew + b * PIECE16, dst, HALF16);
        noc_async_write(xnew + b * PIECE16 + HALF16, dst + FACE16, HALF16);
    }
    cb_pop_front(CB_XTOK, 1);
    if (new_injection != 0) {
        const auto inj = TensorAccessor(inj_args, get_arg_val<uint32_t>(3));
        noc_async_write(new_injection, inj.get_noc_addr(0), ROWS * 32);
    }
    GR_SPAN_MARK(13);
    GR_SPAN_FLUSH(2 * j + 1, scratch + 128);
    noc_async_full_barrier();
}
