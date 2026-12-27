// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_rows_solve writer, one (value head, column block) item: the item's q / k tile to the cores of its key head, the
// row sums of o^2 to the head's four cores, the gated rows to the hub, and off the critical path the base state and
// this pass's record (k columns, delta rows, the coefficients of every accept count).
// Compile-time args: accessors (base, kcols, record).
// Runtime args: 0-2 their addresses, 3 item, 4 head, 5 block, 6 own q / k tile, 7-8 started, calls, 9-10 hub NoC,
//   11 the gated rows' address on the hub, 12 the hub's landed count, 13.. the GROUP - 1 other cores of the key head
//   (NoC x, y), the head's three first; with SOLVE_LANES > 1 then the (first) user; with SOLVE_OUT then out_column.h's.
// Define SOLVE_FOLD: only the state, written to `base`.

#include "api/dataflow/dataflow_api.h"
#include "../../kernels/started.h"
#include "solve.h"
#include "../../kernels/settle.h"
#if defined(SOLVE_OUT)
#include "out_column.h"
#endif

using namespace gdn_solve;

constexpr auto base_args = TensorAccessorArgs<0>();
constexpr auto kcols_args = TensorAccessorArgs<base_args.next_compile_time_args_offset()>();
constexpr auto record_args = TensorAccessorArgs<kcols_args.next_compile_time_args_offset()>();
#if defined(SOLVE_OUT)
constexpr auto packed_args = TensorAccessorArgs<record_args.next_compile_time_args_offset()>();
#endif
constexpr uint32_t peer_arg = 13, PEERS = GROUP - 1, HEAD_PEERS = HEAD_TILES - 1;
constexpr uint32_t lane_arg = peer_arg + 2 * PEERS;

FORCE_INLINE volatile tt_l1_ptr uint32_t* words(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}
FORCE_INLINE uint32_t bits(float value) { return __builtin_bit_cast(uint32_t, value); }

FORCE_INLINE void zero(uint32_t addr, uint32_t bytes) {
    const uint64_t zeros = get_noc_addr(my_x[noc_index], my_y[noc_index], MEM_ZEROS_BASE);
    for (uint32_t at = 0; at < bytes; at += MEM_ZEROS_SIZE) {
        noc_async_read(zeros, addr + at, bytes - at < MEM_ZEROS_SIZE ? bytes - at : MEM_ZEROS_SIZE);
    }
}

void kernel_main() {
    const auto base = TensorAccessor(base_args, get_arg_val<uint32_t>(0));
    const uint32_t item = get_arg_val<uint32_t>(3), head = get_arg_val<uint32_t>(4), block = get_arg_val<uint32_t>(5);
    const auto lane_of = [](uint32_t u) { return LANES == 1 ? 0 : get_arg_val<uint32_t>(lane_arg) + u * CORE_LANES; };
    const uint32_t state = get_write_ptr(CB_STATE);
    const auto write_state = [&](uint32_t u) {
        cb_wait_front(CB_STATE_TOKEN, 1);
        for (uint32_t kt = 0; kt < HEAD_TILES; ++kt) {
            noc_async_write(
                state + (u * HEAD_TILES + kt) * T32, base.get_noc_addr(state_page(lane_of(u), head, kt, block)), T32);
        }
        cb_pop_front(CB_STATE_TOKEN, 1);
    };
#if defined(SOLVE_FOLD)
    write_state(0);
    noc_async_write_barrier();
#else
    const auto kcols = TensorAccessor(kcols_args, get_arg_val<uint32_t>(1));
    const auto record = TensorAccessor(record_args, get_arg_val<uint32_t>(2));
    const uint32_t own = get_arg_val<uint32_t>(6);
    const fused_started::Started started{get_arg_val<uint32_t>(7), get_arg_val<uint32_t>(8)};
    const uint32_t hub_x = get_arg_val<uint32_t>(9), hub_y = get_arg_val<uint32_t>(10);
    uint32_t peer_x[PEERS], peer_y[PEERS];
    for (uint32_t p = 0; p < PEERS; ++p) {
        peer_x[p] = get_arg_val<uint32_t>(peer_arg + 2 * p);
        peer_y[p] = get_arg_val<uint32_t>(peer_arg + 1 + 2 * p);
    }
    const uint32_t x = get_write_ptr(CB_X), sums = get_write_ptr(CB_SUMS), ones = get_write_ptr(CB_ONES);
    const uint32_t scratch = get_write_ptr(CB_SCRATCH_W);
    zero(x, USERS * HEAD_TILES * T16);
    zero(sums, USERS * HEAD_TILES * S32);
    zero(ones, T16);
    noc_async_read_barrier();
    invalidate_l1_cache();
    // the group's cores write into this core's tiles from here on
    for (uint32_t p = 0; p < PEERS; ++p) {
        started.raise(peer_x[p], peer_y[p]);
    }
    for (uint32_t r = 0; r < 16; ++r) {
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ones)[r * 16] = 0x3F80;
        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ones + 2 * FACE16)[r * 16] = 0x3F80;
    }
    invalidate_l1_cache();
    cb_reserve_back(CB_ONES, 1);
    cb_push_back(CB_ONES, 1);

    started.begin_and_wait(PEERS);
    if (own != NO_QK) {
        // k rows are tile rows 0..3, q rows 4..7
        const uint32_t at = x + (own % HEAD_TILES) * T16 + (own < HEAD_TILES ? RUN16 : 0);
        for (uint32_t u = 0; u < USERS; ++u) {
            cb_wait_front(CB_QK, 1);
            const uint32_t rd = get_read_ptr(CB_QK), to = at + u * HEAD_TILES * T16;
            const auto send = [&](uint32_t px, uint32_t py) {
                noc_async_write(rd, get_noc_addr(px, py, to), RUN16);
                noc_async_write(rd + RUN16, get_noc_addr(px, py, to + FACE16), RUN16);
            };
            send(my_x[noc_index], my_y[noc_index]);
            for (uint32_t p = 0; p < PEERS; ++p) {
                send(peer_x[p], peer_y[p]);
            }
            noc_async_write_barrier();
            const uint32_t arrived = get_semaphore(sem_qk(u));
            noc_semaphore_inc(get_noc_addr(my_x[noc_index], my_y[noc_index], arrived), 1);
            for (uint32_t p = 0; p < PEERS; ++p) {
                noc_semaphore_inc(get_noc_addr(peer_x[p], peer_y[p], arrived), 1);
            }
            cb_pop_front(CB_QK, 1);
        }
    }
    for (uint32_t u = 0; u < USERS; ++u) {
        noc_semaphore_wait_min(words(get_semaphore(sem_qk(u))), QK_TILES);
        cb_reserve_back(CB_X, HEAD_TILES);
        cb_push_back(CB_X, HEAD_TILES);
    }

    for (uint32_t u = 0; u < USERS; ++u) {
        cb_wait_front(CB_SUM, 1);
        const uint32_t rd = get_read_ptr(CB_SUM), at = sums + (u * HEAD_TILES + block) * S32;
        noc_async_write(rd, get_noc_addr(my_x[noc_index], my_y[noc_index], at), RUN32);
        for (uint32_t p = 0; p < HEAD_PEERS; ++p) {
            noc_async_write(rd, get_noc_addr(peer_x[p], peer_y[p], at), RUN32);
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < HEAD_PEERS; ++p) {
            noc_semaphore_inc(get_noc_addr(peer_x[p], peer_y[p], get_semaphore(sem_sums(u))), 1);
        }
        cb_pop_front(CB_SUM, 1);
    }
    for (uint32_t u = 0; u < USERS; ++u) {
        noc_semaphore_wait_min(words(get_semaphore(sem_sums(u))), HEAD_PEERS);
        cb_reserve_back(CB_SUMS, HEAD_TILES);
        cb_push_back(CB_SUMS, HEAD_TILES);
    }

    for (uint32_t u = 0; u < USERS; ++u) {
        cb_wait_front(CB_GATED, 1);
        const uint32_t rd = get_read_ptr(CB_GATED);
        const uint32_t to = get_arg_val<uint32_t>(11) + item * STAGE16 + lane_of(u) * RUN16;
        if constexpr (LANES == 1) {
            noc_async_write(rd, get_noc_addr(hub_x, hub_y, to), S16);
        } else {
            noc_async_write(rd, get_noc_addr(hub_x, hub_y, to), RUN16);
            noc_async_write(rd + RUN16, get_noc_addr(hub_x, hub_y, to + LANES * RUN16), RUN16);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(hub_x, hub_y, get_arg_val<uint32_t>(12)), 1);
        cb_pop_front(CB_GATED, 1);
    }

    // off the critical path; the state's token says that the compute is done with the last pass's k rows
    cb_wait_front(CB_DELTA_OUT, USERS);
    cb_wait_front(CB_GATE_COPY, USERS);
    invalidate_l1_cache();
    for (uint32_t u = 0; u < USERS; ++u) {
        const uint32_t own_item = lane_of(u) * ITEMS + item;
        write_state(u);
        for (uint32_t i = 0; i < 2 * HEAD_TILES; ++i) {
            noc_async_write(
                x + (u * HEAD_TILES + i / 2) * T16 + i % 2 * FACE16, kcols.get_noc_addr(own_item, i * RUN16), RUN16);
        }
        noc_async_write(get_read_ptr(CB_DELTA_OUT) + u * S32, record.get_noc_addr(2 * own_item), S32);
        // the state after a + 1 rows is D_a S + sum_{i <= a} c_ai k_i^T delta_i, D_a = d_0 .. d_a, c_ai = d_{i+1} ..
        // d_a
        const auto decay = [&](uint32_t r) {
            return *reinterpret_cast<volatile tt_l1_ptr float*>(
                get_read_ptr(CB_GATE_COPY) + u * S32 + (r * 16 + head) * 4);
        };
        const float d1 = decay(1), d2 = decay(2), d3 = decay(3);
        const float d21 = d2 * d1, d32 = d3 * d2, d0 = decay(0);
        const float total1 = d1 * d0, total2 = d21 * d0;
        const float table[ROWS][1 + ROWS] = {
            {d0, 1.0f, 0.0f, 0.0f, 0.0f},
            {total1, d1, 1.0f, 0.0f, 0.0f},
            {total2, d21, d2, 1.0f, 0.0f},
            {total2 * d3, d21 * d3, d32, d3, 1.0f},
        };
        const uint32_t coefs = scratch + u * SCRATCH_W_BYTES;
        for (uint32_t a = 0; a < ROWS; ++a) {
            for (uint32_t i = 0; i < 1 + ROWS; ++i) {
                words(coefs + a * COEF_ROW)[i] = bits(table[a][i]);
            }
        }
        settle(coefs + (ROWS - 1) * COEF_ROW + ROWS * 4);
        noc_async_write(coefs, record.get_noc_addr(2 * own_item + 1), ROWS * COEF_ROW);
    }
#if defined(SOLVE_OUT)
    const auto out_arg = [](uint32_t i) { return get_arg_val<uint32_t>(lane_arg + 1 + i); };
    out_column::write(TensorAccessor(packed_args, out_arg(0)), out_arg(1), out_arg(2), out_arg(3));
#endif
    noc_async_write_barrier();
    cb_pop_front(CB_GATE_COPY, USERS);
    cb_pop_front(CB_DELTA_OUT, USERS);
#endif
    noc_async_full_barrier();
}
