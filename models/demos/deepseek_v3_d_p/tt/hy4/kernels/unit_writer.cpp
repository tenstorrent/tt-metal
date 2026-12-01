// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The sliced routed experts as a UNIT program (tt/hy4/shared_experts.py routed_unit; the trim "unit"), writer
// (NoC 1; see unit_reader.cpp for the program). Per chunk of at most M_MAX tile rows of its core's slice:
//   - the up weights' K-blocks, BW x N_GU tiles each in the matmul's order, into cb_up (the reader reads gate and
//     down on NoC 0 meanwhile);
//   - then the chunk's output tiles from cb_out, W at a time in the compute kernel's order (N part, tile row,
//     sub-block), written to the output [cap, ND * 32] Bfp8_b tiles at tile row (the slice's first + row), column n.
// A task's tile rows T and its first tile row in the output come from the reader's page (pushed before anything
// else): [T, first] a task.
//
// compile-time args: [cb_up, cb_out, cb_param, M_MAX, P, BW, NB, N_GU, ND, W, weight_tile_bytes, out_tile_bytes]
// runtime args (per core): [slice 0 or NONE, slice 1 or NONE] (the reader's two tasks);
// common runtime args: [gate | up, output] addresses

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

    constexpr uint32_t TASKS = 2;
    const uint32_t slices[TASKS] = {get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1)};
    const uint32_t gate_up_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);

    cb_wait_front(cb_param, 1);  // pushed once by the reader; never popped
    volatile tt_l1_ptr uint32_t* param = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_param));

    for (uint32_t t = 0; t < TASKS; ++t) {
        const uint32_t T = param[2 * t];                    // the task's tile rows
        const uint32_t first_tile_row = param[2 * t + 1];   // its first tile row in the output
        const uint32_t up_row0 = (2 * slices[t] + 1) * KT;  // the slice's first up tile row in gate | up
        for (uint32_t row0 = 0; row0 < T; row0 += M_MAX) {
            const uint32_t M = (T - row0 < M_MAX) ? (T - row0) : M_MAX;
            for (uint32_t b = 0; b < NB; ++b) {
                cb_reserve_back(cb_up, BW * N_GU);
                const uint32_t l1 = get_write_ptr(cb_up);
                for (uint32_t k = 0; k < BW; ++k) {
                    const uint32_t offset = gate_up_addr + (up_row0 + b * BW + k) * wt;
                    for (uint32_t n = 0; n < N_GU; ++n) {
                        noc_async_read(get_noc_addr_from_bank_id<true>(n, offset), l1 + (k * N_GU + n) * wt, wt);
                    }
                }
                noc_async_read_barrier();
                cb_push_back(cb_up, BW * N_GU);
            }
            for (uint32_t p0 = 0; p0 < ND; p0 += P) {
                for (uint32_t m = 0; m < M; ++m) {
                    const uint32_t page_row = (first_tile_row + row0 + m) * ND;
                    for (uint32_t n = 0; n < P; n += W) {
                        cb_wait_front(cb_out, W);
                        const uint32_t l1 = get_read_ptr(cb_out);
                        for (uint32_t i = 0; i < W; ++i) {
                            const uint32_t page = page_row + p0 + n + i;
                            noc_async_write(
                                l1 + i * ot,
                                get_noc_addr_from_bank_id<true>(page % BANKS, out_addr + (page / BANKS) * ot),
                                ot);
                        }
                        noc_async_write_barrier();
                        cb_pop_front(cb_out, W);
                    }
                }
            }
        }
    }
}
