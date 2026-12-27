// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve reader, one (value head, column block) item: the previous pass's record (base state, k columns, delta
// rows, the coefficients of the accept count), then the FIR inputs with every tap's rows in place, z, a, b and the
// item's constants; last this pass's FIR window for the next one. Compile-time args: accessors (accepted, base, kcols,
// record, window, consts, projected). Runtime args: 0-6 their addresses, 7 item, 8 head, 9 block, 10 own q / k tile
// (NO_QK: none).
//   With SOLVE_LANES > 1 also 11 the (first) user and with SOLVE_OUT out_column.h's; with SOLVE_HELD then for each of
//   the core's users the NoC (x, y) and the L1 address of the item's inputs but for `accepted` and `projected`
//   (solve.h HELD_*).
// Define SOLVE_FOLD: only the record's inputs (the state after the accepted rows, no new rows).
// Define SOLVE_LANES > 1: `accepted` is the uint32 row of the users' committed rows, 0 .. ROWS (0: the user's state and
// window stay as they are), and the window is the user's page of `window`, whose rows 0 .. 2 are its history.

#include "api/dataflow/dataflow_api.h"
#include "solve.h"
#if defined(SOLVE_OUT)
#include "out_column.h"
#endif

using namespace gdn_solve;

constexpr auto accepted_args = TensorAccessorArgs<0>();
constexpr auto base_args = TensorAccessorArgs<accepted_args.next_compile_time_args_offset()>();
constexpr auto kcols_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
constexpr auto record_args = TensorAccessorArgs<kcols_args.next_compile_time_args_offset()>();
constexpr auto window_args = TensorAccessorArgs<record_args.next_compile_time_args_offset()>();
constexpr auto const_args = TensorAccessorArgs<window_args.next_compile_time_args_offset()>();
constexpr auto projected_args = TensorAccessorArgs<const_args.next_compile_time_args_offset()>();
static_assert(T16 % MEM_ZEROS_SIZE == 0);
constexpr uint32_t HELD_ARG = LANES == 1 ? 11 : 18;
constexpr uint32_t RECORD_TRID = 1, ROWS_TRID = 2, ZERO_TRID = 3, KROW_TRID = 4;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE uint64_t here(uint32_t addr) { return get_noc_addr(my_x[noc_index], my_y[noc_index], addr); }

void kernel_main() {
    const auto accepted = TensorAccessor(accepted_args, get_arg_val<uint32_t>(0));
    const auto base = TensorAccessor(base_args, get_arg_val<uint32_t>(1));
    const auto kcols = TensorAccessor(kcols_args, get_arg_val<uint32_t>(2));
    const auto record = TensorAccessor(record_args, get_arg_val<uint32_t>(3));
    const uint32_t item = get_arg_val<uint32_t>(7), head = get_arg_val<uint32_t>(8), block = get_arg_val<uint32_t>(9);
    const auto lane_of = [](uint32_t u) { return LANES == 1 ? 0 : get_arg_val<uint32_t>(11) + u * CORE_LANES; };
    const uint32_t scratch = get_write_ptr(CB_SCRATCH);
    const auto coefs_of = [&](uint32_t u) { return scratch + u * SCRATCH_BYTES + 64; };
    const auto windows_of = [&](uint32_t u) { return coefs_of(u) + ROWS * COEF_ROW; };
#if defined(SOLVE_HELD)
    const auto held = [](uint32_t u, uint32_t at) {
        return get_noc_addr(
            get_arg_val<uint32_t>(HELD_ARG + 3 * u),
            get_arg_val<uint32_t>(HELD_ARG + 3 * u + 1),
            get_arg_val<uint32_t>(HELD_ARG + 3 * u + 2) + at);
    };
#endif

    noc_async_read_set_trid(ROWS_TRID);
    noc_async_read(accepted.get_noc_addr(0), scratch, 64);
#if !defined(SOLVE_FOLD)
    const auto window = TensorAccessor(window_args, get_arg_val<uint32_t>(4));
    const auto consts = TensorAccessor(const_args, get_arg_val<uint32_t>(5));
    const auto projected = TensorAccessor(projected_args, get_arg_val<uint32_t>(6));
    uint32_t pages[2];
    const uint32_t tiles = conv_tiles(head, block, get_arg_val<uint32_t>(10), pages);
#if defined(SOLVE_HELD)
    const uint64_t constants = held(0, HELD_CONSTS);
#else
    const uint64_t constants = consts.get_noc_addr(item);
#endif
    cb_reserve_back(CB_SLOT, 2 * TAPS * USERS);
    cb_reserve_back(CB_TAP, 2 * TAPS);
    const uint32_t first_slots = get_write_ptr(CB_SLOT), z = get_write_ptr(CB_Z), ab = get_write_ptr(CB_AB);
    const auto slots_of = [&](uint32_t u) { return first_slots + u * tiles * TAPS * S16; };
#endif
    // the k rows' tiles: their pages have the rows only
    cb_reserve_back(CB_KROW, HEAD_TILES * USERS);
    const uint32_t krow = get_write_ptr(CB_KROW), delta = get_write_ptr(CB_DELTA_IN), state = get_write_ptr(CB_STATE_IN);
    for (uint32_t u = 0; u < USERS; ++u) {
        const uint32_t lane = lane_of(u), own_item = lane * ITEMS + item;
#if defined(SOLVE_HELD)
        const uint64_t coefs_at = held(u, HELD_COEFS), delta_at = held(u, HELD_DELTA);
        const auto state_at = [&](uint32_t kt) { return held(u, HELD_STATE + kt * T32); };
#else
        const uint64_t coefs_at = record.get_noc_addr(2 * own_item + 1), delta_at = record.get_noc_addr(2 * own_item);
        const auto state_at = [&](uint32_t kt) { return base.get_noc_addr(state_page(lane, head, kt, block)); };
#endif
        noc_async_read_set_trid(ROWS_TRID);
        noc_async_read(coefs_at, coefs_of(u), ROWS * COEF_ROW);
#if !defined(SOLVE_FOLD)
        const uint32_t slots = slots_of(u), own_row = lane * RUN16;
        // tap i multiplies window rows i .. i + 3 = history rows i .. 2, then the new rows 0 .. i
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
#if defined(SOLVE_HELD)
                const uint64_t window_at = held(u, HELD_WINDOW + (2 * t + f) * WINDOW_RUN);
#else
                const uint64_t window_at = window.get_noc_addr(lane * WINDOW_TILES + pages[t], f * FACE16);
#endif
                noc_async_read(window_at, windows_of(u) + (2 * t + f) * WINDOW_RUN, WINDOW_RUN);
                const uint64_t rows = projected.get_noc_addr(pages[t], f * FACE16 + own_row);
                for (uint32_t i = 0; i < TAPS; ++i) {
                    noc_async_read(rows, slots + (t * TAPS + i) * S16 + f * RUN16 + (HISTORY - i) * ROW, (i + 1) * ROW);
                }
            }
        }
        if (u == 0) {
            noc_async_read(
                constants + CONST_TAPS + (2 - tiles) * TAPS * S16, get_write_ptr(CB_TAP), tiles * TAPS * S16);
            noc_async_read(constants + CONST_W, get_write_ptr(CB_W), S16);
            noc_async_read(constants + CONST_WORDS, get_write_ptr(CB_CONST), 64);
        }
        for (uint32_t f = 0; f < 2; ++f) {
            const uint32_t from = f * FACE16 + own_row, to = f * RUN16;
            noc_async_read(
                projected.get_noc_addr(Z_TILE0 + head * HEAD_TILES + block, from), z + u * S16 + to, RUN16);
            noc_async_read(projected.get_noc_addr(A_TILE, from), ab + 2 * u * S16 + to, RUN16);
            noc_async_read(projected.get_noc_addr(B_TILE, from), ab + (2 * u + 1) * S16 + to, RUN16);
        }
#endif
        noc_async_read_set_trid(ZERO_TRID);
        for (uint32_t done = 0; done < HEAD_TILES * T16; done += MEM_ZEROS_SIZE) {
            noc_async_read(here(MEM_ZEROS_BASE), krow + u * HEAD_TILES * T16 + done, MEM_ZEROS_SIZE);
        }
        noc_async_read_set_trid(RECORD_TRID);
        noc_async_read(delta_at, delta + u * S32, S32);
        for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
            noc_async_read(state_at(kt), state + (u * HEAD_TILES + kt) * T32, T32);
        }
    }
    noc_async_read_barrier_with_trid(ZERO_TRID);
    noc_async_read_set_trid(KROW_TRID);
    for (uint32_t u = 0; u < USERS; ++u) {
        for (uint32_t i = 0; i < 2 * HEAD_TILES; ++i) {
#if defined(SOLVE_HELD)
            const uint64_t from = held(u, HELD_KROWS + i * RUN16);
#else
            const uint64_t from = kcols.get_noc_addr(lane_of(u) * ITEMS + item, i * RUN16);
#endif
            noc_async_read(from, krow + (u * HEAD_TILES + i / 2) * T16 + i % 2 * FACE16, RUN16);
        }
    }
    noc_async_read_set_trid(ROWS_TRID);
    noc_async_read_barrier_with_trid(ROWS_TRID);
    invalidate_l1_cache();
    uint32_t committed[USERS];
    if constexpr (LANES == 1) {
        const float value = *reinterpret_cast<volatile tt_l1_ptr float*>(scratch);
        const uint32_t a = value <= 0.0f ? 0u : static_cast<uint32_t>(value);
        committed[0] = 1 + (a < ROWS ? a : ROWS - 1);
    } else {
        for (uint32_t u = 0; u < USERS; ++u) {
            committed[u] = words(scratch)[lane_of(u)];
        }
    }
#if !defined(SOLVE_FOLD)
    cb_reserve_back(CB_W, 1);
    cb_push_back(CB_W, 1);
    cb_reserve_back(CB_CONST, 1);
    cb_push_back(CB_CONST, 1);
    cb_reserve_back(CB_Z, USERS);
    cb_push_back(CB_Z, USERS);
    cb_reserve_back(CB_AB, 2 * USERS);
    cb_push_back(CB_AB, 2 * USERS);
    // the history: the previous window's rows behind the committed ones
    for (uint32_t u = 0; u < USERS; ++u) {
        for (uint32_t t = 0; t < tiles; ++t) {
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t history = windows_of(u) + (2 * t + f) * WINDOW_RUN + committed[u] * ROW;
                for (uint32_t i = 0; i < HISTORY; ++i) {
                    noc_async_read(
                        here(history + i * ROW), slots_of(u) + (t * TAPS + i) * S16 + f * RUN16, (HISTORY - i) * ROW);
                }
            }
        }
    }
    noc_async_read_barrier_with_trid(ROWS_TRID);
    cb_push_back(CB_SLOT, tiles * TAPS * USERS);
    cb_push_back(CB_TAP, tiles * TAPS);
#endif
    cb_reserve_back(CB_COEF, USERS);
    for (uint32_t u = 0; u < USERS; ++u) {
        const uint32_t count = committed[u];
        volatile tt_l1_ptr uint32_t* in = words(coefs_of(u) + (count == 0 ? 0 : count - 1) * COEF_ROW);
        volatile tt_l1_ptr uint32_t* out = words(get_write_ptr(CB_COEF) + u * S32);
        for (uint32_t r = 0; r < ROWS; ++r) {
            out[r * 16] = count == 0 ? 0 : in[1 + r];
        }
        out[1] = count == 0 ? 0x3F800000u : in[0];
    }
    invalidate_l1_cache();
    cb_push_back(CB_COEF, USERS);
    noc_async_read_barrier_with_trid(KROW_TRID);
    cb_push_back(CB_KROW, HEAD_TILES * USERS);
    noc_async_read_barrier_with_trid(RECORD_TRID);
    cb_reserve_back(CB_DELTA_IN, USERS);
    cb_push_back(CB_DELTA_IN, USERS);
    cb_reserve_back(CB_STATE_IN, HEAD_TILES * USERS);
    cb_push_back(CB_STATE_IN, HEAD_TILES * USERS);

#if !defined(SOLVE_FOLD)
#if defined(SOLVE_OUT)
    const auto out_arg = [](uint32_t i) { return get_arg_val<uint32_t>(12 + i); };
    out_column::own_reads_done(out_arg);
#endif
    // this pass's window: rows 0..3 are tap 0's, rows 3..6 tap 3's (its page was read above)
    for (uint32_t u = 0; u < USERS; ++u) {
        for (uint32_t t = 0; t < tiles; ++t) {
            const uint32_t page = lane_of(u) * WINDOW_TILES + pages[t];
            for (uint32_t f = 0; f < 2; ++f) {
                const uint32_t first = slots_of(u) + t * TAPS * S16 + f * RUN16;
                noc_async_write(first, window.get_noc_addr(page, f * FACE16), RUN16);
                noc_async_write(
                    first + HISTORY * S16, window.get_noc_addr(page, f * FACE16 + HISTORY * ROW), RUN16);
            }
        }
    }
    noc_async_write_barrier();
#if defined(SOLVE_OUT)
    out_column::request(out_arg);
    out_column::arrive(out_arg(1));
    noc_async_atomic_barrier();
#endif
#endif
    noc_async_read_set_trid(0);
}
