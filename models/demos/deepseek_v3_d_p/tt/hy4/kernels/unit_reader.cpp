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
// runtime arg (per core): [slice or NONE]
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

    const uint32_t slice = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t regions_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t table_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t gate_up_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t down_addr = get_common_arg_val<uint32_t>(5);

    uint32_t count = 0;  // the slice's rows
    uint32_t start = 0;  // its first row in the dispatch buffer (a multiple of 32)
    if (slice != NONE) {
        // L1 scratch, 64-byte aligned: [counts page][region offsets page][expert table, first 64 bytes]
        const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
        noc_async_read(get_noc_addr_from_bank_id<true>(0, counts_addr), l1, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, regions_addr), l1 + experts_page, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, table_addr), l1 + 2 * experts_page, 64);
        noc_async_read_barrier();
        volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        volatile tt_l1_ptr uint32_t* regions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + experts_page);
        const uint32_t id = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 2 * experts_page) + slice;
        if (id < experts_page / 4) {
            count = counts[id];
            start = regions[id];
        }
    }
    // tile rows of the slice, never past the buffer; a region that does not start on a tile row is not this
    // program's (the routing gives every local expert a tile of alignment): nothing is done for it
    uint32_t T = (count + 31) / 32;
    const uint32_t first_tile_row = start / 32;
    if ((start & 31u) != 0 || first_tile_row >= cap_tile_rows) {
        T = 0;
    } else if (T > cap_tile_rows - first_tile_row) {
        T = cap_tile_rows - first_tile_row;
    }

    // the parameters, before anything else: the compute kernel and the writer wait for them first
    cb_reserve_back(cb_param_compute, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_param_compute)) = T;
    cb_push_back(cb_param_compute, 1);
    cb_reserve_back(cb_param_writer, 1);
    volatile tt_l1_ptr uint32_t* pw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_param_writer));
    pw[0] = T;
    pw[1] = first_tile_row;
    cb_push_back(cb_param_writer, 1);
    if (T == 0) {
        return;
    }

    const uint32_t gate_row0 = 2 * slice * KT;  // the slice's first gate tile row in gate | up
    const uint32_t down_row0 = KD * slice;      // its first down tile row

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

    for (uint32_t row0 = 0; row0 < T; row0 += M_MAX) {
        const uint32_t M = (T - row0 < M_MAX) ? (T - row0) : M_MAX;
        read_gate_block(0);
        for (uint32_t b = 0; b < NB; ++b) {
            // the K-block's columns of the chunk's rows of x: a strip a tile row; rows past the count are not read
            // (stale L1 in rows nobody uses: a row's result does not depend on another row)
            for (uint32_t m = 0; m < M; ++m) {
                cb_reserve_back(cb_x_rm, BW);
                const uint32_t l1 = get_write_ptr(cb_x_rm);
                const uint32_t row_base = (row0 + m) * 32;
                const uint32_t real = (row_base + 32 <= count) ? 32 : (count - row_base);
                for (uint32_t r = 0; r < real; ++r) {
                    const uint32_t row = start + row_base + r;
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
