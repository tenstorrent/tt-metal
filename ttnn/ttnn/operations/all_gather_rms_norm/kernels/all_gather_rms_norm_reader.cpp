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
    constexpr uint32_t retile = get_compile_time_arg_val(14);   // W_local % 32 != 0: rebuild the dense gathered tiles
    constexpr uint32_t W_local = get_compile_time_arg_val(15);  // logical per-chip width
    constexpr uint32_t GWt = get_compile_time_arg_val(16);      // tile-columns of the dense gathered row
    constexpr uint32_t cb_stage = get_compile_time_arg_val(17); // retile: scratch page for one source tile
    constexpr auto x_args = TensorAccessorArgs<18>();
    constexpr auto land_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto gamma_args = TensorAccessorArgs<land_args.next_compile_time_args_offset()>();
    constexpr uint32_t W = G * W_local;
    constexpr uint32_t GWt_src = G * Wt;          // landing row stride (tile-columns of the G raw slices)
    constexpr uint32_t partial_cols = W % 32;     // stock: second (partial) scaler tile for the last tile

    size_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t land_addr = get_arg_val<uint32_t>(a++);  // where the peers' raw slices land (= output if aligned)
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
    const auto land_acc = TensorAccessor(land_args, land_addr, x_tile);
    // raw source tile (t, q, c) of slice q: own slice from the input, the others from the landing pages
    auto src_tile_addr = [&](uint32_t t, uint32_t q, uint32_t c) -> uint64_t {
        return q == p ? x_acc.get_noc_addr(t * Wt + c) : land_acc.get_noc_addr(t * GWt_src + q * Wt + c);
    };
    // first / last slice a dense gathered tile j touches
    auto last_slice = [&](uint32_t j) -> uint32_t {
        const uint32_t last_col = (j * 32 + 31) < W ? (j * 32 + 31) : (W - 1);
        return last_col / W_local;
    };
    // Dense gathered tile (t, j) into L1 at dst. Aligned: one NoC read of the source tile. Retile (W_local % 32 != 0):
    // the dense columns [32j, 32j + 32) come from up to a few raw source tiles at a column shift; copy them element by
    // element through the staging page, zero the columns beyond W (the input's own tile padding never enters).
    uint32_t cached_key = 0xffffffff;
    auto fetch_dense = [&](uint32_t t, uint32_t j, uint32_t dst) {
        if constexpr (!retile) {
            noc_async_read(src_tile_addr(t, j / Wt, j % Wt), dst, x_tile);
        } else {
            const uint32_t stage = get_write_ptr(cb_stage);
            const uint32_t col0 = j * 32;
            const uint32_t end = (col0 + 32) < W ? (col0 + 32) : W;
            const uint32_t esz = x_tile / 1024;  // bytes per element (2: bf16, 4: fp32)
            auto pos = [](uint32_t r, uint32_t c) -> uint32_t {
                return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15) << 4) + (c & 15);
            };
            for (uint32_t col = col0; col < end;) {
                const uint32_t q = col / W_local;
                const uint32_t w = col - q * W_local;
                const uint32_t sc = w >> 5, sw = w & 31;
                uint32_t run = end - col;
                if (32 - sw < run) run = 32 - sw;
                if (W_local - w < run) run = W_local - w;
                const uint32_t key = q * Wt + sc;
                if (key != cached_key) {
                    noc_async_read(src_tile_addr(t, q, sc), stage, x_tile);
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    cached_key = key;
                }
                const uint32_t dc = col - col0;
                if (esz == 2) {
                    volatile tt_l1_ptr uint16_t* d = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst);
                    volatile tt_l1_ptr uint16_t* s = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage);
                    for (uint32_t r = 0; r < 32; ++r) {
                        for (uint32_t k = 0; k < run; ++k) {
                            d[pos(r, dc + k)] = s[pos(r, sw + k)];
                        }
                    }
                } else {
                    volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
                    volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage);
                    for (uint32_t r = 0; r < 32; ++r) {
                        for (uint32_t k = 0; k < run; ++k) {
                            d[pos(r, dc + k)] = s[pos(r, sw + k)];
                        }
                    }
                }
                col += run;
            }
            for (uint32_t r = 0; r < 32; ++r) {
                for (uint32_t c = end - col0; c < 32; ++c) {
                    if (esz == 2) {
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst)[pos(r, c)] = 0;
                    } else {
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst)[pos(r, c)] = 0;
                    }
                }
            }
        }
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
            if constexpr (partial_cols > 0) {  // stock: the partial scaler for the last tile of the row
                dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                    cb_scaler,
                    ckernel::PoolType::SUM,
                    ckernel::ReduceDim::REDUCE_ROW,
                    dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>(dfb_scaler, partial_cols);
            }
            generate_bcast_col_scalar(dfb_eps, eps_bits);
        }
        for (uint32_t s = 0; s < n_stats_rows; ++s) {
            const uint32_t t = stats_row0 + s;
            const uint32_t need = get_arg_val<uint32_t>(need_idx + s);
            volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + s * G * 4);
            uint32_t landed_through = 0;  // slices [0, landed_through) known to be in DRAM for this row
            cached_key = 0xffffffff;
            for (uint32_t b0 = 0; b0 < GWt; b0 += block_size) {
                const uint32_t n = (GWt - b0) < block_size ? (GWt - b0) : block_size;
                // the block's last slice (and every earlier one) must have landed
                const uint32_t q_last = last_slice(b0 + n - 1);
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
                for (uint32_t i = 0; i < n; ++i) {
                    fetch_dense(t, b0 + i, wptr);
                    wptr += x_tile;
                }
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
        cached_key = 0xffffffff;
        uint32_t cached_row = 0xffffffff;
        while (idx < end) {
            const uint32_t t = idx / GWt;
            if (t != cached_row) {
                cached_key = 0xffffffff;
                cached_row = t;
            }
            const uint32_t row_end = (t + 1) * GWt;
            const uint32_t seg_end = row_end < end ? row_end : end;
            for (uint32_t b = idx; b < seg_end; b += norm_block) {
                const uint32_t n = (seg_end - b) < norm_block ? (seg_end - b) : norm_block;
                const uint32_t c0 = b - t * GWt;
                cb_reserve_back(cb_xn, norm_block);
                uint32_t wptr = get_write_ptr(cb_xn);
                for (uint32_t i = 0; i < n; ++i) {
                    fetch_dense(t, c0 + i, wptr);
                    wptr += x_tile;
                }
                if constexpr (has_gamma) {
                    cb_reserve_back(cb_gamma, norm_block);
                    const uint32_t gbase = get_write_ptr(cb_gamma);
                    for (uint32_t i = 0; i < n; ++i) {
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
