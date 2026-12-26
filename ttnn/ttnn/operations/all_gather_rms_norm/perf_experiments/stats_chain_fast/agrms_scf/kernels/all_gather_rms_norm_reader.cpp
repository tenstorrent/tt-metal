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
    constexpr uint32_t rd_mode = get_compile_time_arg_val(14);    // stats_chain_fast: 0 stock, 1 trid, 2 batch
    constexpr uint32_t rd_depth = get_compile_time_arg_val(15);   // blocks in flight (1, 2: <= 15 for trids)
    constexpr uint32_t in_blocks = get_compile_time_arg_val(16);  // cb_in depth in blocks
    constexpr auto x_args = TensorAccessorArgs<17>();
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
    const uint32_t need_idx = a;  // per stats row: increments expected per remote slice (links with chunks in it)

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
        // stats_chain_fast: rd_mode 0 = stock (one reserve / reads / barrier / push per block),
        // 1 = trid pipeline (up to rd_depth blocks in flight, each tagged with its own transaction id; the oldest is
        //     pushed as soon as its own reads are flushed), 2 = batch (rd_depth blocks per reserve / barrier / push).
        // cb_in holds in_blocks blocks; block slot addresses are tracked from the CB base (pushes are whole blocks).
        const uint32_t blk_bytes = block_size * x_tile;
        const uint32_t cb_base = get_write_ptr(cb_in);
        uint32_t slot = 0;  // next block slot to write (mod in_blocks)
        for (uint32_t s = 0; s < n_stats_rows; ++s) {
            const uint32_t t = stats_row0 + s;
            const uint32_t need = get_arg_val<uint32_t>(need_idx + s);
            volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + s * G * 4);
            uint32_t landed_through = 0;  // slices [0, landed_through) known to be in DRAM for this row
            uint32_t inflight = 0;        // blocks issued, not pushed (modes 1, 2)
            uint32_t oldest = 0;          // trid ring index of the oldest in-flight block (mode 1)
            auto drain_one = [&]() {
                noc_async_read_barrier_with_trid(oldest + 1);
                cb_push_back(cb_in, block_size);
                oldest = (oldest + 1 == rd_depth) ? 0 : oldest + 1;
                inflight--;
            };
            auto drain_all = [&]() {
                if constexpr (rd_mode == 1) {
                    while (inflight > 0) {
                        drain_one();
                    }
                } else if constexpr (rd_mode == 2) {
                    if (inflight > 0) {
                        noc_async_read_barrier();
                        cb_push_back(cb_in, inflight * block_size);
                        inflight = 0;
                    }
                }
            };
            for (uint32_t b0 = 0; b0 < GWt; b0 += block_size) {
                const uint32_t n = (GWt - b0) < block_size ? (GWt - b0) : block_size;
                // the block's last slice (and every earlier one) must have landed
                const uint32_t q_last = (b0 + n - 1) / Wt;
                if (q_last + 1 > landed_through) {
                    // already landed? (no wait, keep the pipeline full)
                    bool ready = true;
                    for (uint32_t q = landed_through; q <= q_last; ++q) {
                        if (q != p) {
                            invalidate_l1_cache();
                            if (cnt[q] < need) {
                                ready = false;
                            }
                        }
                    }
                    if (!ready) {
                        drain_all();  // hand compute everything already read before blocking
                        MaybeDeviceZoneScope("AGR-RD-LAND-WAIT");
                        for (uint32_t q = landed_through; q <= q_last; ++q) {
                            if (q != p) {
                                noc_semaphore_wait_min(&cnt[q], need);
                            }
                        }
                    }
                    landed_through = q_last + 1;
                }
                if constexpr (rd_mode == 0) {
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
                } else {
                    if constexpr (rd_mode == 1) {
                        if (inflight == rd_depth) {
                            drain_one();
                        }
                    } else {
                        if (inflight == rd_depth) {
                            drain_all();
                        }
                    }
                    cb_reserve_back(cb_in, (inflight + 1) * block_size);
                    uint32_t wptr = cb_base + slot * blk_bytes;
                    slot = (slot + 1 == in_blocks) ? 0 : slot + 1;
                    if constexpr (rd_mode == 1) {
                        noc_async_read_set_trid(((oldest + inflight) % rd_depth) + 1);
                    }
#ifndef AGR_ABL_STATS_RD
                    for (uint32_t i = 0; i < n; ++i) {
                        noc_async_read(src_addr(t, b0 + i), wptr, x_tile);
                        wptr += x_tile;
                    }
#endif
                    inflight++;
                }
            }
            drain_all();
            if constexpr (rd_mode == 1) {
                noc_async_read_set_trid(0);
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
}
