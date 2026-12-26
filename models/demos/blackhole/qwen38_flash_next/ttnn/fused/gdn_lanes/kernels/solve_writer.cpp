// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_lanes solve, writer: the reduce scalers, the rows' coefficient tiles from their gates (solve.h), the state
// brought up to date, what the next pass needs of these rows (k transposed, delta, decays) and the lane's rows of the
// gated output. Compile-time args: 0 rows, 1 value heads, 2 lanes, then TensorAccessorArgs state, last k, last delta,
// last decays, counts,
//   output.  Runtime args: those six addresses, 6 head, 7 lane.
#include "solve.h"
#include "../../kernels/settle.h"

FORCE_INLINE void fence() {
    asm volatile("" ::: "memory");
    invalidate_l1_cache();
}

void kernel_main() {
    constexpr uint32_t rows = get_compile_time_arg_val(0), heads = get_compile_time_arg_val(1);
    constexpr uint32_t lanes = get_compile_time_arg_val(2);
    constexpr auto state_args = TensorAccessorArgs<3>();
    constexpr auto kprev_args = TensorAccessorArgs<state_args.next_compile_time_args_offset()>();
    constexpr auto dprev_args = TensorAccessorArgs<kprev_args.next_compile_time_args_offset()>();
    constexpr auto decays_args = TensorAccessorArgs<dprev_args.next_compile_time_args_offset()>();
    constexpr auto counts_args = TensorAccessorArgs<decays_args.next_compile_time_args_offset()>();
    constexpr auto out_args = TensorAccessorArgs<counts_args.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(state_args, get_arg_val<uint32_t>(0));
    const auto kprev = TensorAccessor(kprev_args, get_arg_val<uint32_t>(1));
    const auto dprev = TensorAccessor(dprev_args, get_arg_val<uint32_t>(2));
    const auto decays = TensorAccessor(decays_args, get_arg_val<uint32_t>(3));
    const auto counts = TensorAccessor(counts_args, get_arg_val<uint32_t>(4));
    const auto out = TensorAccessor(out_args, get_arg_val<uint32_t>(5));
    const uint32_t head = get_arg_val<uint32_t>(6), lane = get_arg_val<uint32_t>(7);
    const uint32_t item = lane * heads + head, row0 = lane * rows;

    // the scalers, 1 (sums) and 1/128 (the mean): one 512 B run each, copied over the tile
    cb_reserve_back(CB_SCALER, 2);
    cb_reserve_back(CB_DIAG, 3);
    cb_reserve_back(CB_M, 2);
    const uint32_t scaler = get_write_ptr(CB_SCALER), diag = get_write_ptr(CB_DIAG), m = get_write_ptr(CB_M);
    for (uint32_t w = 0; w < 128; ++w) {
        words(scaler)[w] = ONE;
        words(scaler + TILE_FP32)[w] = 0x3C000000u;
    }
    fence();
    for (uint32_t part = 1; part < 8; ++part) {
        noc_async_read(get_noc_addr(scaler), scaler + part * 512, 512);
        noc_async_read(get_noc_addr(scaler + TILE_FP32), scaler + TILE_FP32 + part * 512, 512);
    }
    zero_tiles(diag, 3 * TILE_FP32);
    zero_tiles(m, 2 * TILE_FP32);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH) + 192;
    noc_async_read(counts.get_noc_addr(0), scratch, 128);
    noc_async_read_barrier();
    invalidate_l1_cache();
    read_half_state(
        state, item, STATE_TILES / 2, get_write_ptr(CB_STATE));  // this RISC never moves the buffer: its base
    cb_push_back(CB_SCALER, 2);
    const bool committed = reinterpret_cast<const uint32_t*>(scratch)[lane] != 0;

    cb_wait_front(CB_GALL, 2);
    invalidate_l1_cache();
    uint32_t beta[rows], d[rows], product = ONE;
    for (uint32_t r = 0; r < rows; ++r) {
        beta[r] = words(get_read_ptr(CB_GALL))[element(row0 + r, head)];
        d[r] = words(get_read_ptr(CB_GALL) + TILE_FP32)[element(row0 + r, head)];
    }
    for (uint32_t r = 0; r < rows; ++r) {
        product = fmul(product, d[r]);
        const uint32_t at = element(row0 + r, row0 + r);
        words(diag + DIAG_BETA * TILE_FP32)[at] = beta[r];
        words(diag + DIAG_READ * TILE_FP32)[at] = fmul(beta[r], product) ^ SIGN;
        words(diag + DIAG_DECAY * TILE_FP32)[at] = product;
        words(m + M_OUT * TILE_FP32)[at] = ONE;
        uint32_t between = ONE;  // P_rs, s from r - 1 down
        for (uint32_t s = r; s-- > 0;) {
            between = fmul(between, d[s + 1]);
            const uint32_t to = element(row0 + r, row0 + s);
            words(m + M_DELTA * TILE_FP32)[to] = fmul(beta[r], between) ^ SIGN;
            words(m + M_OUT * TILE_FP32)[to] = between;
        }
    }
    fence();
    cb_push_back(CB_DIAG, 3);
    cb_push_back(CB_M, 2);
    volatile tt_l1_ptr uint32_t* record = words(scratch);
    for (uint32_t r = 0; r < 16; ++r) {
        record[r] = r < rows ? d[r] : ONE;
    }
    settle(scratch + 15 * 4);
    noc_async_write(scratch, decays.get_noc_addr(item), 64);

    noc_async_read_barrier();
    *words(get_semaphore(SEM_STATE)) = 1;

    cb_wait_front(CB_KOUT, HT);
    for (uint32_t i = 0; i < HT; ++i) {
        noc_async_write(get_read_ptr(CB_KOUT) + i * TILE_BF16, kprev.get_noc_addr(item * HT + i), TILE_BF16);
    }
    for (uint32_t i = 0; i < HT; ++i) {
        cb_wait_front(CB_SOUT, HT);
        for (uint32_t j = 0; j < HT && committed; ++j) {
            noc_async_write(
                get_read_ptr(CB_SOUT) + j * TILE_FP32, state.get_noc_addr(item * STATE_TILES + i * HT + j), TILE_FP32);
        }
        cb_pop_front(CB_SOUT, HT);
    }
    cb_wait_front(CB_DOUT, HT);
    for (uint32_t j = 0; j < HT; ++j) {
        noc_async_write(get_read_ptr(CB_DOUT) + j * TILE_FP32, dprev.get_noc_addr(item * HT + j), TILE_FP32);
    }
    cb_wait_front(CB_OUTG, HT);
    // rows [first, last) of the item's column tile j: a face's rows are one run
    const auto write_rows = [&](uint32_t j, uint32_t first, uint32_t last) {
        for (uint32_t r = first; r < last;) {
            const uint32_t face_end = (r & ~15u) + 16, end = last < face_end ? last : face_end;
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t offset = element(r, 16 * half) * 2;
                noc_async_write(
                    get_read_ptr(CB_OUTG) + j * TILE_BF16 + offset,
                    out.get_noc_addr(head * HT + j, offset),
                    (end - r) * 32);
            }
            r = end;
        }
    };
    for (uint32_t j = 0; j < HT; ++j) {
        write_rows(j, row0, row0 + rows);
        if (lane + 1 == lanes) {  // the rows past the lanes: exact zeros, as every row that is not this lane's
            write_rows(j, lanes * rows, 32);
        }
    }
    noc_async_write_barrier();
}
