// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The sliced routed experts as a UNIT program (tt/hy4/shared_experts.py routed_unit; the trim "unit"), writer
// (NoC 1; see unit_reader.cpp for the program). Per chunk of at most M_MAX tile rows of a task:
//   - the up weights' K-blocks, BW x N_GU tiles each in the matmul's order, into cb_up (the reader reads gate and
//     down on NoC 0 meanwhile);
//   - then the chunk's output tiles from cb_out, W at a time in the compute kernel's order (N part, tile row,
//     sub-block), written to the output [cap, ND * 32] Bfp8_b tiles at tile row (the task's first + row), column n.
// A task's tile rows, its first tile row in the output and its slice come from the reader's page (pushed before
// anything else): [rows, first, slice] a task.
//
// compile-time args: [cb_up, cb_out, cb_param, M_MAX, P, BW, NB, N_GU, ND, W, weight_tile_bytes, out_tile_bytes]
// runtime args: none; common runtime args: [gate | up, output] addresses

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_up = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_param = get_compile_time_arg_val(2);
    constexpr uint32_t M_MAX = get_compile_time_arg_val(3);
    constexpr uint32_t P = get_compile_time_arg_val(4);
    constexpr uint32_t BW = get_compile_time_arg_val(5);
    constexpr uint32_t NB = get_compile_time_arg_val(6);
    constexpr uint32_t N_GU = get_compile_time_arg_val(7);
    constexpr uint32_t ND = get_compile_time_arg_val(8);
    constexpr uint32_t W = get_compile_time_arg_val(9);
    constexpr uint32_t wt = get_compile_time_arg_val(10);
    constexpr uint32_t ot = get_compile_time_arg_val(11);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t KT = BW * NB;
    static_assert(N_GU == BANKS && ND % P == 0 && P % W == 0 && wt % 64 == 0 && ot % 64 == 0);
    // down part q: bank q % 8's run of P consecutive output tiles (columns b + 8 (j0 + i)); the reader's order
    constexpr uint32_t RUN = ND / BANKS;
    constexpr uint32_t NQ = ND / P;
    static_assert(ND % (BANKS * P) == 0);

    constexpr uint32_t TASKS = 2;
    const uint32_t gate_up_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    // up a quarter K-block (QK K rows) at a time: bank n's QK consecutive tiles as ONE read (n-major) into a not yet
    // filled region of the slot, reordered by local reads into K-row-major order; the last quarter tile by tile
    constexpr uint32_t QK = 4;
    constexpr uint32_t QT = QK * N_GU;
    static_assert(BW == 4 * QK);
    const auto fill = [&](uint32_t row, uint32_t dst) {
        for (uint32_t n = 0; n < N_GU; ++n) {
            noc_async_read(get_noc_addr_from_bank_id<true>(n, gate_up_addr + row * wt), dst + n * QK * wt, QK * wt);
        }
    };
    const auto reorder = [&](uint32_t src, uint32_t dst) {
        for (uint32_t kk = 0; kk < QK; ++kk) {
            for (uint32_t n = 0; n < N_GU; ++n) {
                noc_async_read(get_noc_addr(src + (n * QK + kk) * wt), dst + (kk * N_GU + n) * wt, wt);
            }
        }
    };

    cb_wait_front(cb_param, 1);  // pushed once by the reader; never popped
    volatile tt_l1_ptr uint32_t* param = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_param));
    const uint32_t q0 = param[6];  // the core's first down part (the reader's)

    for (uint32_t t = 0; t < TASKS; ++t) {
        const uint32_t T = param[3 * t];                           // the task's tile rows
        const uint32_t first_tile_row = param[3 * t + 1];          // its first tile row in the output
        const uint32_t up_row0 = (2 * param[3 * t + 2] + 1) * KT;  // the slice's first up tile row in gate | up
        for (uint32_t row0 = 0; row0 < T; row0 += M_MAX) {
            const uint32_t M = (T - row0 < M_MAX) ? (T - row0) : M_MAX;
            for (uint32_t b = 0; b < NB; ++b) {
                cb_reserve_back(cb_up, BW * N_GU);
                const uint32_t l1 = get_write_ptr(cb_up);
                const uint32_t row = up_row0 + b * BW;
                const uint32_t r0 = l1, r1 = l1 + QT * wt, r2 = l1 + 2 * QT * wt, r3 = l1 + 3 * QT * wt;
                fill(row, r3);
                noc_async_read_barrier();
                fill(row + QK, r2);
                reorder(r3, r0);
                noc_async_read_barrier();
                fill(row + 2 * QK, r3);
                reorder(r2, r1);
                noc_async_read_barrier();
                reorder(r3, r2);
                noc_async_read_barrier();
                for (uint32_t kk = 0; kk < QK; ++kk) {
                    const uint32_t offset = gate_up_addr + (row + 3 * QK + kk) * wt;
                    for (uint32_t n = 0; n < N_GU; ++n) {
                        noc_async_read(get_noc_addr_from_bank_id<true>(n, offset), r3 + (kk * N_GU + n) * wt, wt);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_up, BW * N_GU);
            }
            for (uint32_t qi = 0; qi < NQ; ++qi) {
                const uint32_t q = (qi + q0) % NQ;
                const uint32_t bank = q % BANKS;
                const uint32_t j0 = (q / BANKS) * P;
                for (uint32_t m = 0; m < M; ++m) {
                    const uint32_t bank_row = (first_tile_row + row0 + m) * RUN + j0;
                    for (uint32_t n = 0; n < P; n += W) {
                        cb_wait_front(cb_out, W);
                        const uint32_t l1 = get_read_ptr(cb_out);
                        // the sub-block's W tiles are consecutive in the bank: one write
                        noc_async_write(
                            l1, get_noc_addr_from_bank_id<true>(bank, out_addr + (bank_row + n) * ot), W * ot);
                        noc_async_write_barrier();
                        cb_pop_front(cb_out, W);
                    }
                }
            }
        }
    }
}
