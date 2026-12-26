// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker reader (RISCV_1 / NoC0).
//
// 1. stats rows (stats cores): the constant tiles exactly as ttnn.rms_norm's reader
//    (reader_unary_interleaved_ln_large_tensor.cpp:98-118: the reduce scaler helper, eps by generate_bcast_col_scalar),
//    then per row the gathered tiles in column order, one block of `block_size` per barrier (stock's
//    read_block_to_dfb: reserve / push the full block). Global column c belongs to slice q = c / Wt_local: the own
//    slice is read from the input, any other once its landing counter on this core says every link delivered the row
//    (fused write+inc by the peer's port sender, so the bytes are in DRAM). Counters are re-armed by decrement.
// 2. normalize (row-striped, perf experiment norm_row_striped): my stripe of EVERY row of my row group, row by row as
//    each row's 1/RMS tile lands in the cb_rinv ring (see section 2), then per block the x tiles (own slice from input,
//    others from the output) and the gamma tiles (TILE pages, or ROW_MAJOR sticks rebuilt into row 0 of a tile).
//
// Raw code: the stick -> tile row move for ROW_MAJOR gamma (16 words per tile; no helper builds a row-broadcast tile
// from a 32-element stick).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#include "all_gather_rms_norm_striped_walk.hpp"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(2);
    constexpr uint32_t cb_rinv = get_compile_time_arg_val(3);
    constexpr uint32_t cb_xn = get_compile_time_arg_val(4);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(5);
    constexpr uint32_t G = get_compile_time_arg_val(6);
    constexpr uint32_t Wt = get_compile_time_arg_val(7);  // local slice tile-columns
    constexpr uint32_t has_gamma = get_compile_time_arg_val(8);
    constexpr uint32_t gamma_is_rm = get_compile_time_arg_val(9);
    constexpr uint32_t gamma_elem_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t block_size = get_compile_time_arg_val(11);
    constexpr uint32_t norm_block = get_compile_time_arg_val(12);
    constexpr uint32_t R = get_compile_time_arg_val(13);   // row groups of the striped normalize
    constexpr uint32_t S = get_compile_time_arg_val(14);   // cb_rinv ring slots
    constexpr uint32_t Mt = get_compile_time_arg_val(15);  // tile rows
    constexpr auto x_args = TensorAccessorArgs<16>();
    constexpr auto out_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t GWt = G * Wt;

    size_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);
    const uint32_t eps_bits = get_arg_val<uint32_t>(a++);
    const uint32_t counters = get_arg_val<uint32_t>(a++);  // landing counters: [slot][q] words (scratch)
    const uint32_t stats_row0 = get_arg_val<uint32_t>(a++);
    const uint32_t n_stats_rows = get_arg_val<uint32_t>(a++);
    a += 3;                       // (flat-split args, unused by the striped normalize)
    const uint32_t need_idx = a;  // per stats row: increments expected per remote slice (links with chunks in it)
    a += n_stats_rows;
    const uint32_t grp = get_arg_val<uint32_t>(a++);  // my row group
    const uint32_t Cg = get_arg_val<uint32_t>(a++);   // workers in it
    const uint32_t jw = get_arg_val<uint32_t>(a++);   // my index in it
    const uint32_t rps = get_arg_val<uint32_t>(a++);  // stats rows per stats core
    const uint32_t free_base = get_arg_val<uint32_t>(a++);
    const uint32_t flag_base = get_arg_val<uint32_t>(a++);  // semaphore id of slot 0's flag
    const uint32_t stats_xy_idx = a;                        // per stats core: x << 16 | y

    const uint32_t x_tile = get_tile_size(cb_in);
    const auto x_acc = TensorAccessor(x_args, x_addr, x_tile);
    const auto out_acc = TensorAccessor(out_args, out_addr, x_tile);
    // global tile (t, c) of the gathered tensor: own slice from the input, the rest from the output (landed there)
    auto src_addr = [&](uint32_t t, uint32_t c) -> uint64_t {
        const uint32_t q = c / Wt;
        return q == p ? x_acc.get_noc_addr(t * Wt + (c - p * Wt)) : out_acc.get_noc_addr(t * GWt + c);
    };

    // ---------------------------------------------------------------- 1. stats rows
    if (n_stats_rows > 0) {
        DataflowBuffer dfb_scaler(cb_scaler);
        DataflowBuffer dfb_eps(cb_eps);
        {
            MaybeDeviceZoneScope("AGR-RD-CONST");
            dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                cb_scaler,
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW,
                dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>(dfb_scaler);
            generate_bcast_col_scalar(dfb_eps, eps_bits);
        }
        for (uint32_t s = 0; s < n_stats_rows; ++s) {
            const uint32_t t = stats_row0 + s;
            const uint32_t need = get_arg_val<uint32_t>(need_idx + s);
            volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + s * G * 4);
            uint32_t landed_through = 0;  // slices [0, landed_through) known to be in DRAM for this row
            for (uint32_t b0 = 0; b0 < GWt; b0 += block_size) {
                const uint32_t n = (GWt - b0) < block_size ? (GWt - b0) : block_size;
                // the block's last slice (and every earlier one) must have landed
                const uint32_t q_last = (b0 + n - 1) / Wt;
                if (q_last + 1 > landed_through) {
                    MaybeDeviceZoneScope("AGR-RD-LAND-WAIT");
                    for (uint32_t q = landed_through; q <= q_last; ++q) {
                        if (q != p) {
                            noc_semaphore_wait_min(&cnt[q], need);
                        }
                    }
                    landed_through = q_last + 1;
                }
                cb_reserve_back(cb_in, block_size);
                uint32_t wptr = get_write_ptr(cb_in);
#ifndef AGR_ABL_STATS_RD
                for (uint32_t i = 0; i < n; ++i) {
                    noc_async_read(src_addr(t, b0 + i), wptr, x_tile);
                    wptr += x_tile;
                }
#endif
                noc_async_read_barrier();
                cb_push_back(cb_in, block_size);
            }
            // re-arm this row's counters (persistent across calls): subtract what was consumed
            for (uint32_t q = 0; q < G; ++q) {
                if (q != p) {
                    noc_semaphore_inc(get_noc_addr(reinterpret_cast<uint32_t>(&cnt[q])), 0u - need);
                }
            }
        }
        noc_async_atomic_barrier();
    }

    // ---------------------------------------------------------------- 2. normalize: my stripe of every row of my group
    // Per local row i (slot i % S of the cb_rinv ring): (i >= S) once compute has released the slot's previous row,
    // tell the row's stats core this worker's slot is free; wait for the slot flag (a program semaphore, set to the
    // row's generation i / S + 1 by the stats core's writer by NoC multicast after the 1/RMS tile landed in the slot),
    // hand the slot to compute; then the row's x and gamma tiles of my stripe.
    {
        const uint32_t rows = stripe_rows(Mt, R, grp, Cg);
        const uint32_t g_tile = get_tile_size(cb_gamma);
        constexpr uint32_t stick_bytes = 32 * gamma_elem_bytes;
        const auto g_acc = TensorAccessor(gamma_args, gamma_addr, gamma_is_rm ? stick_bytes : g_tile);
        // Slot reuse: row j >= S goes into the slot of row j - S. Its producer may overwrite that slot once every
        // worker of the group has released it, so the "free" increment for row j goes out as soon as compute has popped
        // row j - S (seen as free space in cb_rinv), polled while the reader waits, not when the reader reaches row j.
        uint32_t pushed = 0;     // rows pushed into cb_rinv
        uint32_t next_free = S;  // next row whose "free" increment is not sent yet
        auto send_frees = [&]() {
            while (next_free < rows && next_free - S + 1 <= pushed &&
                   cb_pages_reservable_at_back(cb_rinv, S - pushed + (next_free - S + 1))) {
                const uint32_t tj = grp + next_free * R;
                const uint32_t sc = tj / rps;
                const uint32_t e = get_arg_val<uint32_t>(stats_xy_idx + sc);
                noc_semaphore_inc(get_noc_addr(e >> 16, e & 0xffff, counters + (free_base + tj - sc * rps) * 4), 1);
                ++next_free;
            }
        };
        for (uint32_t i = 0; i < rows; ++i) {
            const uint32_t t = grp + i * R;
            const uint32_t slot = i % S;
            cb_reserve_back(cb_rinv, 1);  // compute is done with the slot's previous row (local row i - S)
            {
                MaybeDeviceZoneScope("AGR-RD-RINV-WAIT");
                volatile tt_l1_ptr uint32_t* flag =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(flag_base + slot));
                const uint32_t gen = i / S + 1;
                while (*flag < gen) {
                    send_frees();
                }
            }
            cb_push_back(cb_rinv, 1);
            ++pushed;
            send_frees();

            MaybeDeviceZoneScope("AGR-RD-NORM");
            const StripeRow sr = stripe_row(i, GWt, Cg, jw);
            for (uint32_t m = 0; m < sr.n; m += norm_block) {
                const uint32_t n = (sr.n - m) < norm_block ? (sr.n - m) : norm_block;
                const uint32_t cbase = sr.c0 + m * Cg;
                cb_reserve_back(cb_xn, norm_block);
                uint32_t wptr = get_write_ptr(cb_xn);
#ifndef AGR_ABL_NORM_DM
                for (uint32_t u = 0; u < n; ++u) {
                    noc_async_read(src_addr(t, cbase + u * Cg), wptr, x_tile);
                    wptr += x_tile;
                }
#endif
                if constexpr (has_gamma) {
                    cb_reserve_back(cb_gamma, norm_block);
                    const uint32_t gbase = get_write_ptr(cb_gamma);
                    for (uint32_t u = 0; u < n; ++u) {
#ifdef AGR_ABL_NORM_DM
                        break;
#endif
                        const uint32_t c = cbase + u * Cg;
                        if constexpr (gamma_is_rm) {
                            noc_async_read(g_acc.get_noc_addr(c), gbase + u * g_tile, stick_bytes);
                        } else {
                            noc_async_read(g_acc.get_noc_addr(c), gbase + u * g_tile, g_tile);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (gamma_is_rm) {
                        // stick elements 16..31 go to face 1 row 0 (row broadcast reads row 0 of faces 0 and 1)
                        constexpr uint32_t half_words = 16 * gamma_elem_bytes / 4;
                        for (uint32_t u = 0; u < n; ++u) {
                            volatile tt_l1_ptr uint32_t* tile =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gbase + u * g_tile);
                            volatile tt_l1_ptr uint32_t* face1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                gbase + u * g_tile + 256 * gamma_elem_bytes);
                            for (uint32_t w = 0; w < half_words; ++w) {
                                face1[w] = tile[half_words + w];
                            }
                        }
                    }
                    cb_push_back(cb_gamma, norm_block);
                } else {
                    noc_async_read_barrier();
                }
                cb_push_back(cb_xn, norm_block);
            }
        }
        noc_async_atomic_barrier();
    }
}
