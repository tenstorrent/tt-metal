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
// 2. normalize range: wait for my rows' 1/RMS tiles (written into cb_rinv by the stats cores' writers, one semaphore
//    increment each), push them, then per block the x tiles (own slice from input, others from the output) and the
//    gamma tiles (TILE pages, or ROW_MAJOR sticks rebuilt into row 0 of a tile).
//
// Raw code: the stick -> tile row move for ROW_MAJOR gamma (16 words per tile; no helper builds a row-broadcast tile
// from a 32-element stick).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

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
    constexpr uint32_t sem_rinv = get_compile_time_arg_val(13);
    constexpr auto x_args = TensorAccessorArgs<14>();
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
    const uint32_t norm_start = get_arg_val<uint32_t>(a++);
    const uint32_t norm_count = get_arg_val<uint32_t>(a++);
    const uint32_t norm_rows = get_arg_val<uint32_t>(a++);
    const uint32_t poll_off = get_arg_val<uint32_t>(a++);  // bytes from `counters`: G words, copy of remote counters
    // per stats row (5 words): need (increments per remote slice = links with a chunk in the row's arrival group),
    // owner (x << 16 | y, NoC coords of the group's owner core), cnt_off (bytes from `counters` of the group's
    // [slot][0] word on the owner), ack_off (bytes, the group's ack word on the owner), owner_is_me.
    // Then the groups this core owns (re-armed at the end): n_owned, n_owned x (cnt_off, ack_off, rows, need).
    const uint32_t row_idx = a;
    const uint32_t own_idx = a + 5 * n_stats_rows;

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
            const uint32_t need = get_arg_val<uint32_t>(row_idx + 5 * s);
            const uint32_t owner = get_arg_val<uint32_t>(row_idx + 5 * s + 1);
            const uint32_t cnt_off = get_arg_val<uint32_t>(row_idx + 5 * s + 2);
            const uint32_t ack_off = get_arg_val<uint32_t>(row_idx + 5 * s + 3);
            const bool owner_is_me = get_arg_val<uint32_t>(row_idx + 5 * s + 4) != 0;
            const uint64_t owner_cnt = get_noc_addr(owner >> 16, owner & 0xffff, counters + cnt_off);
            // local: the counters themselves; remote: a local copy refreshed by NoC reads while waiting
            volatile tt_l1_ptr uint32_t* cnt =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(owner_is_me ? counters + cnt_off : counters + poll_off);
            if (!owner_is_me) {
                // a stale copy (an earlier row's group) must not satisfy this row's waits
                for (uint32_t q = 0; q < G; ++q) {
                    cnt[q] = 0;
                }
            }
            uint32_t landed_through = 0;  // slices [0, landed_through) known to be in DRAM for this row
            for (uint32_t b0 = 0; b0 < GWt; b0 += block_size) {
                const uint32_t n = (GWt - b0) < block_size ? (GWt - b0) : block_size;
                // the block's last slice (and every earlier one) must have landed
                const uint32_t q_last = (b0 + n - 1) / Wt;
                if (q_last + 1 > landed_through) {
                    MaybeDeviceZoneScope("AGR-RD-LAND-WAIT");
                    for (uint32_t q = landed_through; q <= q_last; ++q) {
                        if (q == p) {
                            continue;
                        }
                        if (owner_is_me) {
                            noc_semaphore_wait_min(&cnt[q], need);
                        } else {
                            while (true) {
                                invalidate_l1_cache();
                                if (cnt[q] >= need) {
                                    break;
                                }
                                noc_async_read(owner_cnt, counters + poll_off, G * 4);
                                noc_async_read_barrier();
                            }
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
            if (!owner_is_me) {
                for (uint32_t q = 0; q < G; ++q) {
                    cnt[q] = 0;  // leave the scratch zero at the call boundary (layouts may differ between calls)
                }
            }
            // done with the group's counters for this row: ack to the owner (it re-arms once every row acked)
            noc_semaphore_inc(get_noc_addr(owner >> 16, owner & 0xffff, counters + ack_off), 1);
        }
        noc_async_atomic_barrier();
    }

    // ---------------------------------------------------------------- 2. normalize range
    if (norm_count > 0) {
        cb_reserve_back(cb_rinv, norm_rows);  // the stats cores write into these pages
        {
            MaybeDeviceZoneScope("AGR-RD-RINV-WAIT");
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_rinv)), norm_rows);
        }
        cb_push_back(cb_rinv, norm_rows);

        MaybeDeviceZoneScope("AGR-RD-NORM");
        const uint32_t g_tile = get_tile_size(cb_gamma);
        constexpr uint32_t stick_bytes = 32 * gamma_elem_bytes;
        const auto g_acc = TensorAccessor(gamma_args, gamma_addr, gamma_is_rm ? stick_bytes : g_tile);
        uint32_t idx = norm_start;
        const uint32_t end = norm_start + norm_count;
        while (idx < end) {
            const uint32_t t = idx / GWt;
            const uint32_t row_end = (t + 1) * GWt;
            const uint32_t seg_end = row_end < end ? row_end : end;
            for (uint32_t b = idx; b < seg_end; b += norm_block) {
                const uint32_t n = (seg_end - b) < norm_block ? (seg_end - b) : norm_block;
                const uint32_t c0 = b - t * GWt;
                cb_reserve_back(cb_xn, norm_block);
                uint32_t wptr = get_write_ptr(cb_xn);
#ifndef AGR_ABL_NORM_DM
                for (uint32_t i = 0; i < n; ++i) {
                    noc_async_read(src_addr(t, c0 + i), wptr, x_tile);
                    wptr += x_tile;
                }
#endif
                if constexpr (has_gamma) {
                    cb_reserve_back(cb_gamma, norm_block);
                    const uint32_t gbase = get_write_ptr(cb_gamma);
                    for (uint32_t i = 0; i < n; ++i) {
#ifdef AGR_ABL_NORM_DM
                        break;
#endif
                        if constexpr (gamma_is_rm) {
                            noc_async_read(g_acc.get_noc_addr(c0 + i), gbase + i * g_tile, stick_bytes);
                        } else {
                            noc_async_read(g_acc.get_noc_addr(c0 + i), gbase + i * g_tile, g_tile);
                        }
                    }
                    noc_async_read_barrier();
                    if constexpr (gamma_is_rm) {
                        // stick elements 16..31 go to face 1 row 0 (row broadcast reads row 0 of faces 0 and 1)
                        constexpr uint32_t half_words = 16 * gamma_elem_bytes / 4;
                        for (uint32_t i = 0; i < n; ++i) {
                            volatile tt_l1_ptr uint32_t* tile =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gbase + i * g_tile);
                            volatile tt_l1_ptr uint32_t* face1 = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(
                                gbase + i * g_tile + 256 * gamma_elem_bytes);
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
            idx = seg_end;
        }
    }

    // ---------------------------------------------------------------- 3. re-arm the arrival groups I own
    // Counters and acks are persistent (scratch) and must be zero at every call boundary. A group's counters may be
    // decremented only after every reader of the group has seen them (its ack), so the owner re-arms at the end.
    {
        const uint32_t n_owned = get_arg_val<uint32_t>(own_idx);
        for (uint32_t k = 0; k < n_owned; ++k) {
            const uint32_t g_cnt = get_arg_val<uint32_t>(own_idx + 1 + 4 * k);
            const uint32_t g_ack = get_arg_val<uint32_t>(own_idx + 2 + 4 * k);
            const uint32_t g_rows = get_arg_val<uint32_t>(own_idx + 3 + 4 * k);
            const uint32_t g_need = get_arg_val<uint32_t>(own_idx + 4 + 4 * k);
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + g_ack), g_rows);
            noc_semaphore_inc(get_noc_addr(counters + g_ack), 0u - g_rows);
            for (uint32_t q = 0; q < G; ++q) {
                if (q != p) {
                    noc_semaphore_inc(get_noc_addr(counters + g_cnt + q * 4), 0u - g_need);
                }
            }
        }
        noc_async_atomic_barrier();
    }
}
