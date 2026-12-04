// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader for [y = a + b,] n = rms_norm(y): each tile row of a (and b) in blocks of blk tiles, plus the
// reduce scaler tile (1.0 in row 0 of each face; the 1/W scale is applied in DST).
//
// Adapted from models/experimental/chronos_forecast/ops/add_rms_norm (dense role, -PPLX): also reads the
// gamma row (Wt tiles, rows replicated) once.
// Compile-time args: Wt, blk, fuse_add, rblk, TensorAccessorArgs(a), TensorAccessorArgs(b), TensorAccessorArgs(gamma),
//                    gamma_row0 (fp32 gamma with equal rows: read row 0 only, replicate in L1),
//                    a_local (dense-5: a is a CORE-LOCAL residual: this core's rows live in its own L1 slice of the
//                    L1-interleaved buffer, tile (local row i, col j) at a_addr + (i * Wt + j) * tile bytes)
// Runtime args: a_addr, b_addr, num_rows, start_row, gamma_addr

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/core_local_mem.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t b_addr = get_arg_val<uint32_t>(1);
    // SPLIT (tt/fused_norm.py SPLIT): this core owns the flattened tile range [t0, t1) of the [rows, Wt] tile
    // grid: head = end of row r_first (shared with the previous core), tail = start of row r_last (shared with the
    // next core), full rows between. Schedule (same in reader / compute / writer): head, tail, full rows.
    const uint32_t t0 = get_arg_val<uint32_t>(2);
    const uint32_t t1 = get_arg_val<uint32_t>(3);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(4);

    constexpr uint32_t Wt = get_compile_time_arg_val(0);
    constexpr uint32_t blk = get_compile_time_arg_val(1);
    constexpr bool fuse_add = get_compile_time_arg_val(2) != 0;
    constexpr uint32_t rblk = get_compile_time_arg_val(3);  // tiles per read chunk (divides Wt)
    constexpr auto a_args = TensorAccessorArgs<4>();
    constexpr auto b_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();
    constexpr bool gamma_row0 = get_compile_time_arg_val(g_args.next_compile_time_args_offset()) != 0;
    constexpr bool a_local = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 1) != 0;
    // dense-5: gamma = row-major fp32 replicas [copies, W] (one 4*W-byte page per copy); this core reads page
    // gamma_page (RTA 5) into the staging CB c_5 in ONE read, then scatters it into row 0 of faces 0 / 1 of each tile
    // and replicates as in gamma_row0. (gamma_row0 had all cores read the same 64 B pieces of one [32, W] tensor:
    // 11-39 us of a ~50 us op at 1 row/core, device profile.)
    constexpr bool gamma_rows = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 2) == 1;
    constexpr bool gamma_in_writer = get_compile_time_arg_val(g_args.next_compile_time_args_offset() + 2) == 2;
    constexpr uint32_t gamma_cb_id = tt::CBIndex::c_3;

    constexpr uint32_t a_cb_id = tt::CBIndex::c_0;
    constexpr uint32_t b_cb_id = tt::CBIndex::c_1;
    constexpr uint32_t scaler_cb_id = tt::CBIndex::c_2;

    Noc noc;
    CircularBuffer cb_a(a_cb_id);
    CircularBuffer cb_b(b_cb_id);
    CircularBuffer cb_scaler(scaler_cb_id);
    const uint32_t a_tile_bytes = get_tile_size(a_cb_id);
    const uint32_t b_tile_bytes = fuse_add ? get_tile_size(b_cb_id) : 0;
    const auto a = TensorAccessor(a_args, a_addr);
    const auto b = TensorAccessor(b_args, b_addr);

    cb_scaler.reserve_back(1);
    volatile tt_l1_ptr uint32_t* scaler = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cb_scaler.get_write_ptr());
    for (uint32_t i = 0; i < 512; ++i) {
        scaler[i] = 0;
    }
    constexpr uint32_t one_one_bf16 = 0x3F803F80;
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t i = 0; i < 8; ++i) {
            scaler[face * 128 + i] = one_one_bf16;
        }
    }
    cb_scaler.push_back(1);

    CircularBuffer cb_gamma(gamma_cb_id);
    const uint32_t g_tile_bytes = get_tile_size(gamma_cb_id);
    const auto g = TensorAccessor(g_args, gamma_addr);
    if constexpr (!gamma_in_writer) {
    cb_gamma.reserve_back(Wt);
    if constexpr (gamma_rows) {
        constexpr uint32_t ROW = 64;
        constexpr uint32_t FACE = 1024;
        const uint32_t gamma_page = get_arg_val<uint32_t>(5);
        CircularBuffer cb_stage(tt::CBIndex::c_5);
        const uint32_t stage = cb_stage.get_write_ptr();
        const uint32_t gbase = cb_gamma.get_write_ptr();
        noc_async_read(g.get_noc_addr(gamma_page), stage, Wt * 2 * ROW);
        noc_async_read_barrier();
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t dst = gbase + j * g_tile_bytes;
            noc_async_read(get_noc_addr(stage + j * 2 * ROW), dst, ROW);
            noc_async_read(get_noc_addr(stage + j * 2 * ROW + ROW), dst + FACE, ROW);
        }
        noc_async_read_barrier();
        for (uint32_t r = 1; r < 16; r <<= 1) {
            for (uint32_t j = 0; j < Wt; ++j) {
                const uint32_t t = gbase + j * g_tile_bytes;
                noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
            }
            noc_async_read_barrier();
        }
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t t = gbase + j * g_tile_bytes;
            noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
        }
        noc_async_read_barrier();
    } else if constexpr (gamma_row0) {
        // gamma is [32, W] fp32 with all 32 rows equal. Every core reading all Wt full tiles from DRAM
        // (128 KB per core at W=1024, ~15 MB per call over 120 cores) made this op DRAM-bound at small row counts.
        // Read only row 0 of faces 0 / 1 of each tile (2 x 64 B: the W values) and replicate it locally (L1 -> L1
        // NOC copies): rows [0, r) -> [r, 2r) within faces 0 / 1 for r = 1, 2, 4, 8, then faces 0 / 1 -> 2 / 3.
        // Same bytes in the CB as the full read (bit-identical results).
        constexpr uint32_t ROW = 64;     // one fp32 face row: 16 x 4 B
        constexpr uint32_t FACE = 1024;  // one fp32 face: 16 x 16 x 4 B
        const uint32_t gbase = cb_gamma.get_write_ptr();
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t dst = gbase + j * g_tile_bytes;
            noc_async_read(g.get_noc_addr(j, 0), dst, ROW);
            noc_async_read(g.get_noc_addr(j, FACE), dst + FACE, ROW);
        }
        noc_async_read_barrier();
        for (uint32_t r = 1; r < 16; r <<= 1) {
            for (uint32_t j = 0; j < Wt; ++j) {
                const uint32_t t = gbase + j * g_tile_bytes;
                noc_async_read(get_noc_addr(t), t + r * ROW, r * ROW);
                noc_async_read(get_noc_addr(t + FACE), t + FACE + r * ROW, r * ROW);
            }
            noc_async_read_barrier();
        }
        for (uint32_t j = 0; j < Wt; ++j) {
            const uint32_t t = gbase + j * g_tile_bytes;
            noc_async_read(get_noc_addr(t), t + 2 * FACE, 2 * FACE);
        }
        noc_async_read_barrier();
    } else {
        for (uint32_t j = 0; j < Wt; ++j) {
            noc.async_read(g, cb_gamma, g_tile_bytes, {.page_id = j}, {.offset_bytes = j * g_tile_bytes});
        }
        noc.async_read_barrier();
    }
    cb_gamma.push_back(Wt);
    }  // !gamma_in_writer

    const uint32_t r_first = t0 / Wt, c_head = t0 - r_first * Wt;
    const uint32_t r_last = (t1 - 1) / Wt, c_tail = t1 - r_last * Wt;
    const bool has_head = c_head != 0, has_tail = c_tail != Wt;
    auto read_seg = [&](uint32_t row, uint32_t c0, uint32_t c1) {
        for (uint32_t j0 = c0; j0 < c1; j0 += rblk) {
            cb_a.reserve_back(rblk);
            cb_b.reserve_back(rblk);
            for (uint32_t d = 0; d < rblk; ++d) {
                const uint32_t page = row * Wt + j0 + d;
                if constexpr (a_local) {
                    noc_async_read(get_noc_addr(a_addr + (page - t0) * a_tile_bytes),
                                   cb_a.get_write_ptr() + d * a_tile_bytes, a_tile_bytes);
                } else {
                    noc.async_read(a, cb_a, a_tile_bytes, {.page_id = page}, {.offset_bytes = d * a_tile_bytes});
                }
                noc.async_read(b, cb_b, b_tile_bytes, {.page_id = page}, {.offset_bytes = d * b_tile_bytes});
            }
            noc.async_read_barrier();
            cb_a.push_back(rblk);
            cb_b.push_back(rblk);
        }
    };
    if (has_head) {
        read_seg(r_first, c_head, Wt);
    }
    if (has_tail) {
        read_seg(r_last, 0, c_tail);
    }
    for (uint32_t row = r_first + (has_head ? 1 : 0); row + (has_tail ? 1 : 0) <= r_last; ++row) {
        read_seg(row, 0, Wt);
    }
    // partial sum(y^2) tiles from the neighbours (their writers NOC-write them into our mailbox CBs, then bump
    // semaphore 0 (from the previous core: our head row) / 1 (from the next core: our tail row))
    if (has_head) {
        CircularBuffer cb_ml(tt::CBIndex::c_29);
        cb_ml.reserve_back(1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
        cb_ml.push_back(1);
    }
    if (has_tail) {
        CircularBuffer cb_mr(tt::CBIndex::c_30);
        cb_mr.reserve_back(1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
        cb_mr.push_back(1);
    }
}
