// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The sliced routed experts as a UNIT program (tt/hy4/shared_experts.py routed_unit; the trim "unit"), reader.
//
// Every core of the grid runs the program; its one runtime argument is its index c. The reader reads the chip's
// counts and region offsets (one page each, indexed by the global expert id) and the first word of the local-expert
// table, and derives the SAME piece table on every core: each local slice e of T_e tile rows is cut into
// ceil(T_e / R) near-equal pieces (R = M_MAX, grown by M_MAX only if there would be more than 2 N pieces), pieces
// numbered in slice order; core c takes piece c (task 0) and piece c + N (task 1). No multicast, no semaphore,
// nothing a core waits for from another core, no fabric. This kernel (NoC 0):
//   - tells the compute kernel ([rows 0, rows 1]) and the writer ([rows, first tile row, slice] a task) its tasks,
//     one page each, pushed before anything else (rows 0: nothing to do);
//   - per chunk of at most M_MAX tile rows and per gate / up K-block b (BW K tiles): the K-block's columns of the
//     chunk's rows of x, row-major bf16, one strip (32 rows x BW x 32 values) a tile row, for the compute kernel to
//     tilize; and the gate weights' K-block, BW x N_GU tiles in the matmul's order (K row major). gate is read ONE
//     block ahead of x. (up: the writer, NoC 1.)
//   - then per N part of P output tiles, DK down K rows at a time: those rows' P tiles each (one barrier a batch).
//
// A page p of a DRAM-interleaved tensor is in bank p % 8 at (p / 8) * page. gate | up [entries * 2 * 6144, 256] bfp4
// tiles (576 B): gate tile (k, n) of local slice e is tile row 2 e * KT + k, column n: bank n at that tile row * 576
// (8 tile columns = one a bank); down [entries * 256, 6144]: tile (k, n) of slice e is page (KD e + k) * ND + n.
// x: the dispatch buffer [cap, 6144] bf16 row-major, a page a row.
//
// compile-time args: [cb_x_rm, cb_gate, cb_down, cb_param_compute, cb_param_writer, cb_scratch, M_MAX, P, BW, NB,
//                     N_GU, KD, ND, experts_page, row_bytes, cap_tile_rows, weight_tile_bytes, LOCAL, N_CORES]
// runtime args (per core): [core index]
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
    constexpr uint32_t LOCAL = get_compile_time_arg_val(17);
    constexpr uint32_t N_CORES = get_compile_time_arg_val(18);
    constexpr uint32_t BANKS = 8;
    constexpr uint32_t KT = BW * NB;                   // gate / up K tiles (the hidden size in tiles)
    constexpr uint32_t strip_row_bytes = BW * 32 * 2;  // a K-block's columns of one row, bf16
    constexpr uint32_t DK = 4;                         // down K rows a read batch (cb_down: two batches)
    static_assert(N_GU == BANKS && ND % BANKS == 0 && ND % P == 0 && experts_page % 64 == 0 && row_bytes % 64 == 0);
    static_assert(row_bytes == KT * 32 * 2 && wt % 64 == 0 && strip_row_bytes % 64 == 0);
    static_assert(KD % DK == 0 && N_CORES >= 1 && LOCAL <= 2 * N_CORES && M_MAX >= 1);
    // down part q: bank q % 8's run of P consecutive tiles (columns b + 8 (j0 + i)), one read a K row
    constexpr uint32_t RUN = ND / BANKS;  // tiles of a down / output tile row in one bank
    constexpr uint32_t NQ = ND / P;       // parts
    static_assert(ND % (BANKS * P) == 0 && NQ == (RUN / P) * BANKS);

    constexpr uint32_t TASKS = 2;
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t counts_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t regions_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t table_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t gate_up_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t down_addr = get_common_arg_val<uint32_t>(5);

    uint32_t slice[TASKS] = {0, 0};  // the task's local slice
    uint32_t count[TASKS] = {0, 0};  // the slice's rows
    uint32_t start[TASKS] = {0, 0};  // its first row in the dispatch buffer (a multiple of 32)
    uint32_t row_a[TASKS] = {0, 0};  // the task's first tile row within the slice
    uint32_t rows[TASKS] = {0, 0};   // the task's tile rows
    {
        // L1 scratch, 64-byte aligned: [counts page][region offsets page][expert table, first 64 bytes]
        const uint32_t l1 = (get_write_ptr(cb_scratch) + 63) & ~63u;
        noc_async_read(get_noc_addr_from_bank_id<true>(0, counts_addr), l1, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, regions_addr), l1 + experts_page, experts_page);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, table_addr), l1 + 2 * experts_page, 64);
        noc_async_read_barrier();
        // (this processor reads the three pages itself, at the same L1 address every launch: what it cached of the
        // previous launch's pages must go, as in the module's other kernels that read NoC-written L1)
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* counts = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1);
        volatile tt_l1_ptr uint32_t* regions = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + experts_page);
        const uint32_t base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(l1 + 2 * experts_page);
        constexpr uint32_t n_exp = experts_page / 4;
        // tile rows of a slice, never past the buffer; a region that does not start on a tile row is not this
        // program's (the routing gives every local expert a tile of alignment): nothing is done for it
        const auto slice_tile_rows = [&](uint32_t e) -> uint32_t {
            if (base + e >= n_exp) {
                return 0;
            }
            const uint32_t c = counts[base + e];
            const uint32_t s = regions[base + e];
            const uint32_t first_tile_row = s / 32;
            if ((s & 31u) != 0 || first_tile_row >= cap_tile_rows) {
                return 0;
            }
            const uint32_t T = (c + 31) / 32;
            return (T > cap_tile_rows - first_tile_row) ? (cap_tile_rows - first_tile_row) : T;
        };
        // the piece size: M_MAX tile rows, larger only if the pieces would not fit two a core
        uint32_t R = M_MAX;
        while (true) {
            uint32_t total = 0;
            for (uint32_t e = 0; e < LOCAL; ++e) {
                total += (slice_tile_rows(e) + R - 1) / R;
            }
            if (total <= 2 * N_CORES) {
                break;
            }
            R += M_MAX;
        }
        // the pieces in slice order; core me takes piece me and piece me + N_CORES
        uint32_t g = 0;
        for (uint32_t e = 0; e < LOCAL; ++e) {
            const uint32_t T = slice_tile_rows(e);
            const uint32_t p = (T + R - 1) / R;
            for (uint32_t j = 0; j < p; ++j, ++g) {
                const uint32_t t = (g == me) ? 0 : ((g == me + N_CORES) ? 1 : TASKS);
                if (t < TASKS) {
                    slice[t] = e;
                    count[t] = counts[base + e];
                    start[t] = regions[base + e];
                    row_a[t] = j * T / p;
                    rows[t] = (j + 1) * T / p - row_a[t];
                }
            }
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
        pw[3 * t] = rows[t];
        pw[3 * t + 1] = start[t] / 32 + row_a[t];  // the task's first tile row in the output
        pw[3 * t + 2] = slice[t];                  // its slice (the writer's up weights)
    }
    const uint32_t q0 = me % NQ;  // the core's first down part (staggered over the banks)
    pw[6] = q0;
    cb_push_back(cb_param_writer, 1);

    // gate is read a quarter K-block (QK K rows) at a time: bank n's QK consecutive tiles of column n as ONE read
    // (n-major), then reordered by local reads into the matmul's K-row-major order. Staging: S (one quarter, behind
    // the scratch's pages) and the slot's not yet filled regions, so a quarter's DRAM fill is in flight during the
    // previous quarter's reorder.
    constexpr uint32_t QK = 4;
    constexpr uint32_t QT = QK * N_GU;  // tiles a quarter
    static_assert(BW == 4 * QK);
    const uint32_t stage = ((get_write_ptr(cb_scratch) + 63) & ~63u) + 2 * experts_page + 64;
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

    uint32_t gate_row0 = 0;  // the task's slice's first gate tile row in gate | up
    const auto read_gate_block = [&](uint32_t b) {
        cb_reserve_back(cb_gate, BW * N_GU);
        const uint32_t l1 = get_write_ptr(cb_gate);
        const uint32_t row = gate_row0 + b * BW;
        const uint32_t r0 = l1, r1 = l1 + QT * wt, r2 = l1 + 2 * QT * wt, r3 = l1 + 3 * QT * wt;
        fill(row, stage);
        noc_async_read_barrier();
        fill(row + QK, r2);
        reorder(stage, r0);
        noc_async_read_barrier();
        fill(row + 2 * QK, r3);
        reorder(r2, r1);
        noc_async_read_barrier();
        fill(row + 3 * QK, stage);
        reorder(r3, r2);
        noc_async_read_barrier();
        reorder(stage, r3);
        noc_async_read_barrier();
        cb_push_back(cb_gate, BW * N_GU);
    };

    for (uint32_t t = 0; t < TASKS; ++t) {
        gate_row0 = 2 * slice[t] * KT;
        const uint32_t down_row0 = KD * slice[t];  // the slice's first down tile row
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
            // down: per N part (a bank's run of P tiles), DK K rows at a time, the part's P tiles of each row as ONE
            // read (K row major in cb_down)
            for (uint32_t qi = 0; qi < NQ; ++qi) {
                const uint32_t q = (qi + q0) % NQ;
                const uint32_t bank = q % BANKS;
                const uint32_t j0 = (q / BANKS) * P;
                for (uint32_t k = 0; k < KD; k += DK) {
                    cb_reserve_back(cb_down, DK * P);
                    const uint32_t l1 = get_write_ptr(cb_down);
                    for (uint32_t kk = 0; kk < DK; ++kk) {
                        const uint32_t r = down_row0 + k + kk;
                        noc_async_read(
                            get_noc_addr_from_bank_id<true>(bank, down_addr + (r * RUN + j0) * wt),
                            l1 + kk * P * wt,
                            P * wt);
                    }
                    noc_async_read_barrier();
                    cb_push_back(cb_down, DK * P);
                }
            }
        }
    }
}
