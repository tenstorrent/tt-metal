// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC pre mix + the sublayer's RMSNorm (mhc_mix.mhc_mix_norm), reader. A unit is a row tile r: the compact
// h_pre coefficient tile (as reader_mhc_mix.cpp's MHC_PRE_V3: element (t, c) = coefficient 2 (c / 16) + c % 2 of row
// t, from comb columns 0 ... 3) into CB_COL, then per column tile c the N stream tiles x[r, i, c] (page
// (r * N + i) * CT + c) into CB_X, BLOCK columns under one read barrier.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"
#include "api/debug/kernel_profiler.hpp"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t comb_addr = get_common_arg_val<uint32_t>(1);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(1);
    constexpr uint32_t cb_col = get_compile_time_arg_val(2);
    constexpr uint32_t N = get_compile_time_arg_val(3);
    constexpr uint32_t CT = get_compile_time_arg_val(4);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(5);
    constexpr auto x_args = TensorAccessorArgs<6>();
    constexpr auto comb_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    static_assert(CT % BLOCK == 0, "column blocks");

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t raw_page = get_local_cb_interface(cb_raw).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_comb = TensorAccessor(comb_args, comb_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cbraw(cb_raw), cbcol(cb_col);
    cbraw.reserve_back(1);  // private scratch, never pushed
    volatile tt_l1_ptr uint16_t* comb_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_raw));

    for (uint32_t r = start; r < start + count; ++r) {
        DeviceZoneScopedN("MNR-ROW");  // device-profiler zone (no-op without the profiler)
        noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cbcol.reserve_back(1);
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_col));
        for (uint32_t t = 0; t < 32; ++t) {
            for (uint32_t fc = 0; fc < 2; ++fc) {
                // columns 2 fc (even) and 2 fc + 1: one aligned 32-bit word of the face row
                const uint32_t word =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(comb_w)[tile_word(t, 2 * fc) >> 1];
                const uint32_t base = ((t >> 4) * 2 + fc) * 128 + (t & 15) * 8;
                for (uint32_t w = 0; w < 8; ++w) {
                    dst[base + w] = word;
                }
            }
        }
        cbcol.push_back(1);

        for (uint32_t c0 = 0; c0 < CT; c0 += BLOCK) {
            cbx.reserve_back(BLOCK * N);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                for (uint32_t i = 0; i < N; ++i) {
                    noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + i) * CT + c0 + b},
                                   {.offset_bytes = (b * N + i) * x_page});
                }
            }
            noc.async_read_barrier();
            cbx.push_back(BLOCK * N);
        }
    }
}
