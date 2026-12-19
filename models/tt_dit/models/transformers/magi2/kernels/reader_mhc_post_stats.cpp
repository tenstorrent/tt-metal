// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix + the new streams' statistics (mhc_stats.mhc_post_stats). Core (q, j) owns column chunk q (CC
// column tiles of each stream) and the row tiles r = j, j + J, ... Once: the phi rows of its chunk, in the compute
// kernel's order (o, cl, w): page ((o * CT + q * CC + cl) * WT + w). Per row tile: the N + 1 compact coefficient
// tiles (h_res row-major from `comb`, h_post from `post` at column POST_OFF); per column c of the chunk: the N stream
// tiles x[r, i, c] and y[r, c].

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t post_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t phi_addr = get_common_arg_val<uint32_t>(4);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = get_compile_time_arg_val(1);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(2);
    constexpr uint32_t cb_col = get_compile_time_arg_val(3);
    constexpr uint32_t cb_phi = get_compile_time_arg_val(4);
    constexpr uint32_t N = get_compile_time_arg_val(5);
    constexpr uint32_t CT = get_compile_time_arg_val(6);
    constexpr uint32_t CC = get_compile_time_arg_val(7);
    constexpr uint32_t WT = get_compile_time_arg_val(8);
    constexpr uint32_t RT = get_compile_time_arg_val(9);
    constexpr uint32_t J = get_compile_time_arg_val(10);
    constexpr uint32_t POST_OFF = get_compile_time_arg_val(11);
    constexpr auto x_args = TensorAccessorArgs<12>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<comb_args.next_compile_time_args_offset()>();
    constexpr auto phi_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    constexpr uint32_t N_COL = N + 1;
    static_assert(N == 4, "compact coefficient tiles: 4 coefficients per row");

    const uint32_t core_i = core_index();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t y_page = get_local_cb_interface(cb_y).fifo_page_size;
    const uint32_t raw_page = get_local_cb_interface(cb_raw).fifo_page_size;
    const uint32_t col_page = get_local_cb_interface(cb_col).fifo_page_size;
    const uint32_t phi_page = get_local_cb_interface(cb_phi).fifo_page_size;

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_y = TensorAccessor(y_args, y_addr);
    const auto s_comb = TensorAccessor(comb_args, comb_addr);
    const auto s_post = TensorAccessor(post_args, post_addr);
    const auto s_phi = TensorAccessor(phi_args, phi_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cby(cb_y), cbraw(cb_raw), cbcol(cb_col), cbphi(cb_phi);

    auto read_phi = [&]() {
        cbphi.reserve_back(N * CC * WT);
        for (uint32_t o = 0; o < N; ++o) {
            for (uint32_t cl = 0; cl < CC; ++cl) {
                for (uint32_t w = 0; w < WT; ++w) {
                    noc.async_read(s_phi, cbphi, phi_page, {.page_id = (o * CT + q * CC + cl) * WT + w},
                                   {.offset_bytes = ((o * CC + cl) * WT + w) * phi_page});
                }
            }
        }
        noc.async_read_barrier();
        cbphi.push_back(N * CC * WT);
    };
    read_phi();

    // private scratch, never pushed: two slots of (comb, post) raw tiles, the next unit's read while this one's
    // coefficient tiles are built
    cbraw.reserve_back(4);
    const uint32_t raw_base = get_write_ptr(cb_raw);
    auto read_raw = [&](uint32_t r, uint32_t slot) {
        noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = (2 * slot) * raw_page});
        noc.async_read(s_post, cbraw, raw_page, {.page_id = r}, {.offset_bytes = (2 * slot + 1) * raw_page});
    };
    if (j < RT) {
        read_raw(j, 0);
        noc.async_read_barrier();
    }
    uint32_t slot = 0;
    for (uint32_t r = j; r < RT; r += J) {
        DeviceZoneScopedN("PSR-UNIT");  // device-profiler zones (no-ops without the profiler)
        // the unit's CC column positions (CB_X / CB_Y hold three units) and the next unit's coefficients in flight
        // while the coefficient tiles are built
        cbx.reserve_back(CC * N);
        cby.reserve_back(CC);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            const uint32_t c = q * CC + cl;
            for (uint32_t i = 0; i < N; ++i) {
                noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + i) * CT + c},
                               {.offset_bytes = (cl * N + i) * x_page});
            }
            noc.async_read(s_y, cby, y_page, {.page_id = r * CT + c}, {.offset_bytes = cl * y_page});
        }
        if (r + J < RT) {
            read_raw(r + J, 1 - slot);
        }
        // N + 1 compact coefficient tiles (compute_mhc_post_stats.cpp): tile k < N holds h_res[k, 0..3] (comb columns
        // k * N ...), tile N h_post[0..3] (post columns POST_OFF ...); element (t, c) = coefficient 2 (c / 16) + c % 2
        // of row t, written as 32-bit pairs (c even, c odd)
        volatile tt_l1_ptr uint32_t* comb_w =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw_base + (2 * slot) * raw_page);
        volatile tt_l1_ptr uint32_t* post_w =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw_base + (2 * slot + 1) * raw_page);
        cbcol.reserve_back(N_COL);
        const uint32_t col_base = get_write_ptr(cb_col);
        {
            DeviceZoneScopedN("PSR-BUILD");
            // per row t: the 4 coefficients are columns off ... off + 3 of face (t / 16, 0) (off % 4 == 0, off + 3 < 16):
            // two aligned 32-bit words (coefficients 0 | 1, 2 | 3), each stored 8 times into its face row (unrolled
            // stores: the build is RISC-V instruction bound)
            for (uint32_t k = 0; k < N_COL; ++k) {
                volatile tt_l1_ptr uint32_t* src = (k < N) ? comb_w : post_w;
                const uint32_t off = (k < N) ? k * N : POST_OFF;
                volatile tt_l1_ptr uint32_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(col_base + k * col_page);
                for (uint32_t t = 0; t < 32; ++t) {
                    volatile tt_l1_ptr uint32_t* row = src + (((t >> 4) * 2 * 256 + (t & 15) * 16 + off) >> 1);
                    const uint32_t w0 = row[0], w1 = row[1];
                    volatile tt_l1_ptr uint32_t* d0 = dst + ((t >> 4) * 2) * 128 + (t & 15) * 8;
                    volatile tt_l1_ptr uint32_t* d1 = d0 + 128;
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; ++w) {
                        d0[w] = w0;
                        d1[w] = w1;
                    }
                }
            }
        }
        noc.async_read_barrier();
        cbcol.push_back(N_COL);
        cbx.push_back(CC * N);
        cby.push_back(CC);
        slot = 1 - slot;
    }
}
