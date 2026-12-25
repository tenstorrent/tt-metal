// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_gather_rms_norm — worker reader (RISCV_1 / NoC0).
//
// Per worker: rows [row0, row0 + nrows) x local tile-cols [col0, col0 + ncols) of this chip's slice.
//   1. constant tiles: the reduce scaler (helper) and stock's eps tile (generate_bcast_col_scalar: bf16 truncation of
//      eps in column 0, exactly ttnn.rms_norm's reader);
//   2. x tiles of every own row, resident for both passes (one barrier per `read_block` tiles);
//   3. gamma tiles of the own columns (TILE pages, or ROW_MAJOR sticks rebuilt into row 0 of a tile);
//   4. after the hub's stats-ready multicast: per own row, one fp32 tile whose column k holds partial k
//      (k = q * NG + g: chip q, column group g) of that row's sum of squares, from this core's copy of the stats
//      scratch; columns >= K stay zero (the tile is zeroed first) so the SFPU row reduce sums exactly the K partials.
//
// Raw code (no helper covers it): the eps tile (stock's generator, kept bit-identical on purpose: the helper's
// FirstColumn auxiliary tile rounds fp32->bf16, stock truncates) and the column scatter of the K partial vectors
// (32 positions per vector — not a tile fill).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel/dataflow/generate_bcast_scalar_metal2.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"

namespace {
// Index (in elements) of tile element (r, c) in the 4-face tile layout.
FORCE_INLINE uint32_t tile_pos(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * 256 + ((r & 15) << 4) + (c & 15);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_x_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(1);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(2);
    constexpr uint32_t cb_gamma = get_compile_time_arg_val(3);
    constexpr uint32_t cb_stats = get_compile_time_arg_val(4);
    constexpr uint32_t G = get_compile_time_arg_val(5);
    constexpr uint32_t Wt = get_compile_time_arg_val(6);  // tile-cols of the local slice
    constexpr uint32_t has_gamma = get_compile_time_arg_val(7);
    constexpr uint32_t gamma_is_rm = get_compile_time_arg_val(8);  // ROW_MAJOR sticks (one 32-element stick per page)
    constexpr uint32_t gamma_elem_bytes = get_compile_time_arg_val(9);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(10);
    constexpr uint32_t read_block = get_compile_time_arg_val(11);
    constexpr uint32_t sem_stats_ready = get_compile_time_arg_val(12);
    constexpr uint32_t partial_w = get_compile_time_arg_val(13);    // valid columns of the slice's last tile (0 = all)
    constexpr uint32_t slice_w = get_compile_time_arg_val(14);      // W_local (logical)
    constexpr uint32_t gamma_pages = get_compile_time_arg_val(15);  // pages of the gamma tensor
    constexpr uint32_t cb_gamma_stage = get_compile_time_arg_val(16);
    constexpr auto x_args = TensorAccessorArgs<17>();
    constexpr auto gamma_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    size_t a = 0;
    const uint32_t x_addr = get_arg_val<uint32_t>(a++);
    const uint32_t gamma_addr = get_arg_val<uint32_t>(a++);
    const uint32_t row0 = get_arg_val<uint32_t>(a++);
    const uint32_t nrows = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);
    const uint32_t ncols = get_arg_val<uint32_t>(a++);
    const uint32_t p = get_arg_val<uint32_t>(a++);        // this chip's position in the group
    const uint32_t Mt = get_arg_val<uint32_t>(a++);       // tile-rows of the whole tensor (stats slot stride)
    const uint32_t NG = get_arg_val<uint32_t>(a++);       // column groups (stats partials per chip and row)
    const uint32_t scratch = get_arg_val<uint32_t>(a++);  // stats scratch: [G][Mt][NG] x 32 fp32

    DataflowBuffer dfb_scaler(cb_scaler);
    DataflowBuffer dfb_stats(cb_stats);
    DataflowBuffer dfb_eps(cb_eps);

    {
        MaybeDeviceZoneScope("AGR-RD-CONST");
        if constexpr (partial_w > 0) {
            // full scaler, then the partial one (padding columns of the slice's last tile zeroed)
            dataflow_kernel_lib::prepare_reduce_auxiliary_tiles<
                cb_scaler,
                compute_kernel_lib::ReduceAlgorithm::Native,
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW,
                partial_w>(dfb_scaler, 1.0f);
        } else {
            dataflow_kernel_lib::calculate_and_prepare_reduce_scaler<
                cb_scaler,
                ckernel::PoolType::SUM,
                ckernel::ReduceDim::REDUCE_ROW,
                dataflow_kernel_lib::SUM_AND_MAX_REDUCE_FACTOR>(dfb_scaler);
        }
        generate_bcast_col_scalar(dfb_eps, eps_bits);
    }

    // x: every own row, resident.
    {
        MaybeDeviceZoneScope("AGR-RD-X");
        const uint32_t x_tile_bytes = get_tile_size(cb_x_tiles);
        const auto x_acc = TensorAccessor(x_args, x_addr, x_tile_bytes);
        for (uint32_t t = 0; t < nrows; ++t) {
            const uint32_t page0 = (row0 + t) * Wt + col0;
            for (uint32_t c = 0; c < ncols; c += read_block) {
                const uint32_t n = (ncols - c) < read_block ? (ncols - c) : read_block;
                cb_reserve_back(cb_x_tiles, n);
                uint32_t wptr = get_write_ptr(cb_x_tiles);
                for (uint32_t i = 0; i < n; ++i) {
                    noc_async_read_tile(page0 + c + i, x_acc, wptr);
                    wptr += x_tile_bytes;
                }
                noc_async_read_barrier();
                cb_push_back(cb_x_tiles, n);
            }
        }
    }

    // gamma: the own columns of the full-W weight (global tile-col p * Wt + c), resident across rows.
    if constexpr (has_gamma) {
        MaybeDeviceZoneScope("AGR-RD-GAMMA");
        const uint32_t g_tile_bytes = get_tile_size(cb_gamma);
        const uint32_t gcol0 = p * Wt + col0;
        cb_reserve_back(cb_gamma, ncols);
        const uint32_t base = get_write_ptr(cb_gamma);
        if constexpr (slice_w % 32 != 0) {
            // The slice starts mid-tile of the full-W gamma: tile c of this slice needs gamma[p*W_local + 32c, +32),
            // a window across two gamma pages. Stage both pages, then build row 0 of the tile (the only row the row
            // broadcast reads) element by element.
            const uint32_t stage = get_write_ptr(cb_gamma_stage);
            constexpr uint32_t page_bytes = gamma_is_rm ? 32 * gamma_elem_bytes : 1024 * gamma_elem_bytes;
            const auto g_acc = TensorAccessor(gamma_args, gamma_addr, page_bytes);
            const uint32_t start0 = p * slice_w + col0 * 32;
            for (uint32_t i = 0; i < ncols; ++i) {
                const uint32_t s0 = start0 + 32 * i;
                const uint32_t k0 = s0 / 32, off = s0 % 32;
                const uint32_t k1 = (k0 + 1 < gamma_pages) ? k0 + 1 : k0;
                noc_async_read(g_acc.get_noc_addr(k0), stage, page_bytes);
                noc_async_read(g_acc.get_noc_addr(k1), stage + g_tile_bytes, page_bytes);
                noc_async_read_barrier();
                invalidate_l1_cache();
                const uint32_t dst = base + i * g_tile_bytes;
                for (uint32_t e = 0; e < 32; ++e) {
                    const uint32_t se = off + e;
                    const uint32_t pg = se >> 5, idx = se & 31;
                    const uint32_t sidx = gamma_is_rm ? idx : (idx < 16 ? idx : 256 + idx - 16);
                    const uint32_t didx = e < 16 ? e : 256 + e - 16;
                    const uint32_t src = stage + pg * g_tile_bytes;
                    if constexpr (gamma_elem_bytes == 4) {
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst)[didx] =
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src)[sidx];
                    } else {
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(dst)[didx] =
                            reinterpret_cast<volatile tt_l1_ptr uint16_t*>(src)[sidx];
                    }
                }
            }
        } else if constexpr (gamma_is_rm) {
            // Page k = elements [32k, 32k + 32). Row-broadcast reads row 0 of faces 0 and 1: elements 0-15 go to
            // face 0 row 0 (offset 0), 16-31 to face 1 row 0 (offset 256 elements). Read the whole stick to offset 0,
            // then move its second half.
            constexpr uint32_t stick_bytes = 32 * gamma_elem_bytes;
            const auto g_acc = TensorAccessor(gamma_args, gamma_addr, stick_bytes);
            for (uint32_t i = 0; i < ncols; ++i) {
                noc_async_read(g_acc.get_noc_addr(gcol0 + i), base + i * g_tile_bytes, stick_bytes);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            constexpr uint32_t half_words = 16 * gamma_elem_bytes / 4;
            for (uint32_t i = 0; i < ncols; ++i) {
                volatile tt_l1_ptr uint32_t* tile =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * g_tile_bytes);
                volatile tt_l1_ptr uint32_t* face1 =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + i * g_tile_bytes + 256 * gamma_elem_bytes);
                for (uint32_t w = 0; w < half_words; ++w) {
                    face1[w] = tile[half_words + w];
                }
            }
        } else {
            const auto g_acc = TensorAccessor(gamma_args, gamma_addr, g_tile_bytes);
            for (uint32_t i = 0; i < ncols; ++i) {
                noc_async_read_tile(gcol0 + i, g_acc, base + i * g_tile_bytes);
            }
            noc_async_read_barrier();
        }
        cb_push_back(cb_gamma, ncols);
    }

    // stats: wait for the hub's multicast (every chip's partials are now in this core's scratch copy).
    {
        MaybeDeviceZoneScope("AGR-RD-STATS-WAIT");
        volatile tt_l1_ptr uint32_t* ready =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_stats_ready));
        noc_semaphore_wait_min(ready, 1);
    }
    {
        MaybeDeviceZoneScope("AGR-RD-STATS");
        invalidate_l1_cache();
        for (uint32_t t = 0; t < nrows; ++t) {
            const uint32_t tg = row0 + t;
            dfb_stats.reserve_back(1);
            dataflow_kernel_lib::zero_tile(dfb_stats);
            volatile tt_l1_ptr uint32_t* tile =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dfb_stats.get_write_ptr());
            for (uint32_t q = 0; q < G; ++q) {
                for (uint32_t g = 0; g < NG; ++g) {
                    const uint32_t k = q * NG + g;
                    volatile tt_l1_ptr uint32_t* v =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + ((q * Mt + tg) * NG + g) * 128);
                    for (uint32_t r = 0; r < 32; ++r) {
                        tile[tile_pos(r, k)] = v[r];
                    }
                }
            }
            dfb_stats.push_back(1);
        }
    }
}
