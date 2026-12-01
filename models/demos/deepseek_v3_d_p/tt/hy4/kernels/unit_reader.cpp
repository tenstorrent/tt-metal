// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The sliced routed experts as a UNIT program (tt/hy4/shared_experts.py routed_unit; the trim "unit"), reader.
//
// One core takes ONE local expert-slice (its runtime argument: the slice's index among the chip's local experts, or
// NONE) with all of that slice's dispatched rows, and computes gate / up, the activation and down for them alone:
// no multicast, no semaphore, nothing a core waits for from another core, no fabric. This kernel (NoC 0):
//   - reads the chip's counts and region offsets (one page each, indexed by the global expert id) and the first
//     word of the local-expert table (the group's first id), and tells the compute kernel and the writer the slice's
//     tile rows T and its first tile row in the dispatch buffer / the output (one page each, pushed before anything
//     else; T = 0: nothing to do);
//   - per chunk of at most M_MAX tile rows and per gate / up K-block b (BW K tiles): the K-block's columns of the
//     chunk's rows of x, row-major bf16, one strip (32 rows x BW x 32 values) a tile row, for the compute kernel to
//     tilize; and the gate weights' K-block, BW x N_GU tiles in the matmul's order (K row major). gate is read ONE
//     block ahead of x, so that the weights of block b + 1 land while block b is multiplied. (up: the writer, NoC 1.)
//   - then per N part of P output tiles and per down K row: that row's P down tiles.
//
// A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page. gate | up [entries * 2 * 6144, 256] bfp4
// tiles (576 B): gate tile (k, n) of local slice e is tile row 2 e * KT + k, column n: bank n at that tile row * 576
// (8 tile columns = one a bank); down [entries * 256, 6144]: tile (k, n) of slice e is page (KD e + k) * ND + n.
// x: the dispatch buffer [cap, 6144] bf16 row-major, a page a row.
//
// compile-time args: [cb_x_rm, cb_gate, cb_down, cb_param_compute, cb_param_writer, cb_scratch, M_MAX, P, BW, NB,
//                     N_GU, KD, ND, experts_page, row_bytes, cap_tile_rows, weight_tile_bytes]
// runtime args (per core): [slice 0 or NONE, slice 1 or NONE, lo, hi]: the core's two tasks: of each slice the tile
//                           rows [min(T, lo), min(T, hi)) (T: the slice's tile rows). One core a slice with all its
//                           rows: [e, NONE, 0, 0xFFFF]
// common runtime args: [x, counts, region offsets, expert table, gate | up, down] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_x_rm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_gate = get_compile_time_arg_val(1);
    constexpr uint32_t cb_down = get_compile_time_arg_val(2);
    constexpr uint32_t cb_param_compute = get_compile_time_arg_val(3);
    constexpr uint32_t cb_param_writer = get_compile_time_arg_val(4);
    constexpr uint32_t cb_scratch = get_compile_time_arg_val(5);
    constexpr uint32_t M_MAX = get_compile_time_arg_val(6);
    constexpr uint32_t P = get_compile_time_arg_val(7);
    constexpr uint32_t BW = get_compile_time_arg_val(8);
    constexpr uint32_t NB = get_compile_time_arg_val(9);
    constexpr uint32_t N_GU = get_compile_time_arg_val(10);
    constexpr uint32_t KD = get_compile_time_arg_val(11);
    constexpr uint32_t ND = get_compile_time_arg_val(12);
    constexpr uint32_t experts_page = get_compile_time_arg_val(13);
    constexpr uint32_t row_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t cap_tile_rows = get_compile_time_arg_val(15);
    constexpr uint32_t wt = get_compile_time_arg_val(16);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t NONE = 0xFFFFFFFF;
    constexpr uint32_t KT = BW * NB;                   // gate / up K tiles (the hidden size in tiles)
    constexpr uint32_t strip_row_bytes = BW * 32 * 2;  // a K-block's columns of one row, bf16
    static_assert(N_GU == BANKS && ND % BANKS == 0 && ND % P == 0 && experts_page % 64 == 0 && row_bytes % 64 == 0);
    static_assert(row_bytes == KT * 32 * 2 && wt % 64 == 0 && strip_row_bytes % 64 == 0);

    // the core's tasks: up to two slices, of each the tile rows [min(T, lo), min(T, hi)) (T: the slice's tile rows)
    constexpr uint32_t TASKS = 2;
    const uint32_t slices[TASKS] = {get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1)};
    const uint32_t lo = get_arg_val<uint32_t>(2);
    const uint32_t hi = get_arg_val<uint32_t>(3);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t regions_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t table_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t gate_up_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t down_addr = get_common_arg_val<uint32_t>(5);

    uint32_t count[TASKS] = {0, 0};  // the slice's rows
    uint32_t start[TASKS] = {0, 0};  // its first row in the dispatch buffer (a multiple of 32)
    uint32_t row_a[TASKS] = {0, 0};  // the task's first tile row within the slice
    uint32_t rows[TASKS] = {0, 0};   // the task's tile rows
    if (slices[0] != NONE || slices[1] != NONE) {
        // L1 scratch, 64-byte aligned: [counts page][region offsets page][expert table, first 64 bytes]
        const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
        noc_async_read(get_noc_addr_from_bank_id<true>(0, counts_addr), l1, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, regions_addr), l1 + experts_page, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, table_addr), l1 + 2 * experts_page, 64);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        volatile tt_l1_ptr uint32_t* regions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + experts_page);
        const uint32_t base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 2 * experts_page);
        for (uint32_t t = 0; t < TASKS; ++t) {
            if (slices[t] == NONE || base + slices[t] >= experts_page / 4) {
                continue;
            }
            count[t] = counts[base + slices[t]];
            start[t] = regions[base + slices[t]];
            // tile rows of the slice, never past the buffer; a region that does not start on a tile row is not
            // this program's (the routing gives every local expert a tile of alignment): nothing is done for it
            uint32_t T = (count[t] + 31) / 32;
            const uint32_t first_tile_row = start[t] / 32;
            if ((start[t] & 31u) != 0 || first_tile_row >= cap_tile_rows) {
                T = 0;
            } else if (T > cap_tile_rows - first_tile_row) {
                T = cap_tile_rows - first_tile_row;
            }
            row_a[t] = (T < lo) ? T : lo;
            rows[t] = ((T < hi) ? T : hi) - row_a[t];
        }
    }

    // the parameters, before anything else: the compute kernel and the writer wait for them first
    cb_reserve_back(cb_param_compute, 1);
    volatile tt_l1_ptr uint32_t* pc = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_param_compute));
    pc[0] = rows[0];
    pc[1] = rows[1];
    cb_push_back(cb_param_compute, 1);
    cb_reserve_back(cb_param_writer, 1);
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_param_writer));
    for (uint32_t t = 0; t < TASKS; ++t) {
        pw[2 * t] = rows[t];
        pw[2 * t + 1] = start[t] / 32 + row_a[t];  // the task's first tile row in the output
    }
    cb_push_back(cb_param_writer, 1);

    uint32_t gate_row0 = 0;  // the task's slice's first gate tile row in gate | up
    const auto read_gate_block = [&](uint32_t b) {
        cb_reserve_back(cb_gate, BW * N_GU);
        const uint32_t l1 = get_write_ptr(cb_gate);
        for (uint32_t k = 0; k < BW; ++k) {
            const uint32_t offset = gate_up_addr + (gate_row0 + b * BW + k) * wt;
            for (uint32_t n = 0; n < N_GU; ++n) {
                noc_async_read(get_noc_addr_from_bank_id<true>(n, offset), l1 + (k * N_GU + n) * wt, wt);
            }
        }
        noc_async_read_barrier();
        cb_push_back(cb_gate, BW * N_GU);
    };

    for (uint32_t t = 0; t < TASKS; ++t) {
        gate_row0 = 2 * slices[t] * KT;
        const uint32_t down_row0 = KD * slices[t];  // the slice's first down tile row
        const uint32_t row_end = row_a[t] + rows[t];
        for (uint32_t row0 = row_a[t]; row0 < row_end; row0 += M_MAX) {
            const uint32_t M = (row_end - row0 < M_MAX) ? (row_end - row0) : M_MAX;
            read_gate_block(0);
            for (uint32_t b = 0; b < NB; ++b) {
                // the K-block's columns of the chunk's rows of x: a strip a tile row; rows past the count are not read
                // (stale L1 in rows nobody uses: a row's result does not depend on another row)
                for (uint32_t m = 0; m < M; ++m) {
                    cb_reserve_back(cb_x_rm, BW);
                    const uint32_t l1 = get_write_ptr(cb_x_rm);
                    const uint32_t row_base = (row0 + m) * 32;
                    const uint32_t real = (row_base + 32 <= count[t]) ? 32 : (count[t] - row_base);
                    for (uint32_t r = 0; r < real; ++r) {
                        const uint32_t row = start[t] + row_base + r;
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(
                                row % BANKS, x_addr + (row / BANKS) * row_bytes + b * strip_row_bytes),
                            l1 + r * strip_row_bytes,
                            strip_row_bytes);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_x_rm, BW);
                }
                if (b + 1 < NB) {
                    read_gate_block(b + 1);
                }
            }
            // down: per N part, per K row, the part's P tiles of that row
            for (uint32_t p0 = 0; p0 < ND; p0 += P) {
                for (uint32_t k = 0; k < KD; ++k) {
                    cb_reserve_back(cb_down, P);
                    const uint32_t l1 = get_write_ptr(cb_down);
                    const uint32_t page0 = (down_row0 + k) * ND + p0;
                    for (uint32_t j = 0; j < P; ++j) {
                        const uint32_t page = page0 + j;
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(page % BANKS, down_addr + (page / BANKS) * wt),
                            l1 + j * wt,
                            wt);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_down, P);
                }
            }
        }
    }
}
