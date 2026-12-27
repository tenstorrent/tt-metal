// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// ple_rows worker j, BRISC: hands the landed embedding rows to compute, the statistics to the hub, the landed scales as
// column tiles to compute, this pass's normalized rows into the tap slot that reads one and into the state; last the
// new residual rows, in place.  Compile-time args: accessors (residual, normalized).  Runtime args: 0 j, 1 residual, 2
// normalized, 3-4 hub NoC, 5 this device's landing slots on the hub, 6 their other parity's offset, 7 the hub's call
// counter.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/settle.h"
#include "ple_rows.h"

using namespace ple_rows;

constexpr auto residual_args = TensorAccessorArgs<0>();
constexpr auto normalized_args = TensorAccessorArgs<residual_args.next_compile_time_args_offset()>();

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

void kernel_main() {
    const uint32_t j = get_arg_val<uint32_t>(0), hx = get_arg_val<uint32_t>(3), hy = get_arg_val<uint32_t>(4);
    const auto residual = TensorAccessor(residual_args, get_arg_val<uint32_t>(1));
    const auto normalized = TensorAccessor(normalized_args, get_arg_val<uint32_t>(2));
    const uint32_t scratch = get_write_ptr(CB_SCRATCH_W);
    volatile tt_l1_ptr uint32_t* flag = words(get_semaphore(SEM_FLAG));

    noc_async_read(get_noc_addr(hx, hy, get_arg_val<uint32_t>(7)), scratch, 16);  // the hub raises it when it ends
    noc_async_read_barrier();
    invalidate_l1_cache();
    const uint32_t slot = get_arg_val<uint32_t>(5) + ((words(scratch)[0] + 1) & 1) * get_arg_val<uint32_t>(6);
    noc_semaphore_wait_min(flag, 1);
    cb_reserve_back(CB_E, K_TILES);
    cb_push_back(CB_E, K_TILES);

    // compute's order: q^2, k^2, k q (a tile per branch), v^2 (one); the runs' order: k^2, q^2, k q, v^2
    constexpr uint32_t place[QUANTITIES] = {1, 0, 2, 3};
    for (uint32_t i = 0; i < QUANTITIES; ++i) {
        const uint32_t tiles = i + 1 < QUANTITIES ? BRANCHES : 1;
        cb_wait_front(CB_SUMS, tiles);
        invalidate_l1_cache();
        const uint32_t from = get_read_ptr(CB_SUMS), line = scratch + i * STAT_RUN;
        for (uint32_t r = 0; r < ROWS; ++r) {
            for (uint32_t b = 0; b < BRANCHES; ++b) {
                words(line)[r * BRANCHES + b] = words(from + (tiles == 1 ? 0 : b) * S32)[r * 16];
            }
        }
        settle(line + STAT_RUN - 4);
        noc_async_write(
            line, get_noc_addr(hx, hy, slot + (place[i] * WORKERS + j) * STAT_RUN), STAT_RUN);
        cb_pop_front(CB_SUMS, tiles);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(hx, hy, get_semaphore(SEM_COUNT)), 1);

    noc_semaphore_wait_min(flag, 2);
    invalidate_l1_cache();
    const uint32_t scales = get_write_ptr(CB_LAND);
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t cb = i == 0 ? CB_COEF : CB_RC;
        cb_reserve_back(cb, BRANCHES);
        const uint32_t to = get_write_ptr(cb);
        for (uint32_t b = 0; b < BRANCHES; ++b) {  // only column 0 of the tiles is read
            for (uint32_t r = 0; r < ROWS; ++r) {
                words(to + b * S32)[r * 16] = words(scales + i * STAT_RUN)[r * BRANCHES + b];
            }
        }
        settle(to + (BRANCHES - 1) * S32 + (ROWS - 1) * 64);
        cb_push_back(cb, BRANCHES);
    }

    // the only slot of the first three taps that reads this pass: tap 2 of row 3 reads its row 0
    static_assert((TAPS - 2) * DILATION + ROWS - 1 == HISTORY && (TAPS - 1) * DILATION == HISTORY);
    cb_wait_front(CB_NORM_ROWS, 1);  // the reader wrote the others
    cb_reserve_back(CB_SLOT, (TAPS - 1) * BRANCHES);
    const uint32_t slots = get_write_ptr(CB_SLOT), norm = get_write_ptr(CB_NORM);
    cb_wait_front(CB_XTOK, 1);
    invalidate_l1_cache();
    uint32_t last = 0;
    for (uint32_t b = 0; b < BRANCHES; ++b) {
        for (uint32_t face = 0; face < 2; ++face) {
            const uint32_t from = norm + b * S16 + face * HALF16;
            const uint32_t to = slots + ((TAPS - 2) * BRANCHES + b) * S16 + face * HALF16 + (ROWS - 1) * ROW16;
            for (uint32_t w = 0; w < ROW16 / 4; ++w) {
                words(to)[w] = words(from)[w];
            }
            last = to + ROW16 - 4;
            for (uint32_t r = 0; r < ROWS; ++r) {  // the state's tile of row r has the branches as its rows
                noc_async_write(
                    from + r * ROW16, normalized.get_noc_addr(r * WORKERS + j, face * FACE16 + b * ROW16), ROW16);
            }
        }
    }
    settle(last);
    cb_push_back(CB_SLOT, (TAPS - 1) * BRANCHES);

    for (uint32_t b = 0; b < BRANCHES; ++b) {
        cb_wait_front(CB_XNEW, b + 1);
        const uint32_t from = get_read_ptr(CB_XNEW) + b * S16;
        const uint64_t page = residual.get_noc_addr(b * WORKERS + j);
        noc_async_write(from, page, HALF16);
        noc_async_write(from + HALF16, page + FACE16, HALF16);
    }
    noc_async_full_barrier();
    cb_pop_front(CB_XNEW, BRANCHES);
}
