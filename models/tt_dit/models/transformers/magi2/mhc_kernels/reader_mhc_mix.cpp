// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC stream mix (after the GLM-5.3 mhc_post_mix v1 kernels, bf16 io). Per position p = r * Ct + c (token-tile
// r, column-tile c): streams the n stream tiles x[r, i, c] (page (r*n + i)*Ct + c) and, with HAS_Y, y[r, c]. Per
// token-tile r (once, before its first position): fetches the bf16 coefficient tiles of r (comb [T, n_out*n], post
// [T, n_out]) and builds the coefficient COLUMN tiles -- tile k holds coefficient k (comb columns o*n + i, then the
// post columns) in column 0 of every row -- for the compute kernel's column-broadcast datacopy.
//
// bf16 tile layout (32x32, 4 faces of 16x16, row-major within a face): datum (t, c) sits at halfword
// ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    // buffer addresses: common runtime args (one set per launch); the per-core work range: runtime args (fixed per
    // shape, so the host reuses one program descriptor and only rewrites the addresses)
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t y_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t comb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t post_addr = get_common_arg_val<uint32_t>(3);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
#ifdef MHC_UNIT  // a36 "pmss": the deal is over units of MHC_UNIT consecutive positions
    const uint32_t num_pos = (BASE + (core_i < REM ? 1 : 0)) * MHC_UNIT;
    const uint32_t start_pos = (core_i * BASE + (core_i < REM ? core_i : REM)) * MHC_UNIT;
#else
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);
#endif

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = get_compile_time_arg_val(1);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(2);
    constexpr uint32_t cb_col = get_compile_time_arg_val(3);
    constexpr uint32_t n = get_compile_time_arg_val(4);
    constexpr uint32_t n_out = get_compile_time_arg_val(5);
    constexpr bool has_y = get_compile_time_arg_val(6) != 0;
    constexpr uint32_t Ct = get_compile_time_arg_val(7);
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto y_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto comb_args = TensorAccessorArgs<y_args.next_compile_time_args_offset()>();
    constexpr auto post_args = TensorAccessorArgs<comb_args.next_compile_time_args_offset()>();
    constexpr uint32_t n_comb = n_out * n;
    constexpr uint32_t n_coef = n_comb + (has_y ? n_out : 0);

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const uint32_t y_page = get_local_cb_interface(cb_y).fifo_page_size;
    const uint32_t raw_page = get_local_cb_interface(cb_raw).fifo_page_size;
    const uint32_t col_page = get_local_cb_interface(cb_col).fifo_page_size;

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_y = TensorAccessor(y_args, y_addr);
    const auto s_comb = TensorAccessor(comb_args, comb_addr);
    const auto s_post = TensorAccessor(post_args, post_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cby(cb_y), cbraw(cb_raw), cbcol(cb_col);

    // The raw-tile scratch is reserved once and never pushed: it is private to this kernel.
    cbraw.reserve_back(2);
    const uint32_t raw_base = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint16_t* comb_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base);
    volatile tt_l1_ptr uint16_t* post_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base + raw_page);

    uint32_t cur_r = 0xFFFFFFFFu;
    bool col_zeroed = false;
#ifdef MHC_RB
    uint32_t next_batch = start_pos;
#endif
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;

#if MHC_PRE_V3
        // a42 "prev3" (compute MHC_MODE 4): one compact coefficient tile per row tile, element (t, c) = coefficient
        // k = 2 (c / 16) + c % 2 of row t (magi_pre_v3_sfpu.hpp), written as 32-bit pairs (c even, c odd)
        if (r != cur_r) {
            noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = 0});
            noc.async_read_barrier();
            cbcol.reserve_back(1);
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_col));
            for (uint32_t t = 0; t < 32; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const uint32_t lo = comb_w[tile_word(t, MHC_COMB_OFF + 2 * fc)];
                    const uint32_t hi = comb_w[tile_word(t, MHC_COMB_OFF + 2 * fc + 1)];
                    const uint32_t word = lo | (hi << 16);
                    const uint32_t base = ((t >> 4) * 2 + fc) * 128 + (t & 15) * 8;
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[base + w] = word;
                    }
                }
            }
            cbcol.push_back(1);
            cur_r = r;
            (void)col_zeroed;
            (void)post_w;
            (void)col_page;
        }
#endif
        if (r != cur_r) {
            noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = 0});
            if constexpr (has_y) {
                noc.async_read(s_post, cbraw, raw_page, {.page_id = r}, {.offset_bytes = raw_page});
            }
            noc.async_read_barrier();

            // the CB holds exactly n_coef tiles: this reserve waits for the compute kernel to have consumed the
            // previous token-tile's set
            cbcol.reserve_back(n_coef);
            const uint32_t col_base = get_write_ptr(cb_col);
            if (!col_zeroed) {
                noc.async_write_zeros(cbcol, n_coef * col_page);
                noc.write_zeros_l1_barrier();
                col_zeroed = true;
            }
            for (uint32_t k = 0; k < n_coef; ++k) {
                volatile tt_l1_ptr uint16_t* src = (k < n_comb) ? comb_w : post_w;
                const uint32_t kc = (k < n_comb) ? k + MHC_COMB_OFF : k - n_comb + MHC_POST_OFF;
                volatile tt_l1_ptr uint16_t* dst =
                    reinterpret_cast<volatile tt_l1_ptr uint16_t*>(col_base + k * col_page);
                for (uint32_t t = 0; t < 32; ++t) {
                    dst[tile_word(t, 0)] = src[tile_word(t, kc)];
                }
            }
            cbcol.push_back(n_coef);
            cur_r = r;
        }

#ifdef MHC_RB
        // a42 "mixrb": up to MHC_RB positions of one row tile per read barrier (more reads in flight; the CBs hold
        // two batches); data movement only
        if (p == next_batch) {
            const uint32_t row_end = (r + 1) * Ct;
            const uint32_t lim = start_pos + num_pos < row_end ? start_pos + num_pos : row_end;
            const uint32_t nb = lim - p < MHC_RB ? lim - p : MHC_RB;
            cbx.reserve_back(nb * n);
            if constexpr (has_y) {
                cby.reserve_back(nb);
            }
            for (uint32_t bi = 0; bi < nb; ++bi) {
                for (uint32_t i = 0; i < n; ++i) {
                    noc.async_read(s_x, cbx, x_page, {.page_id = (r * n + i) * Ct + c + bi},
                                   {.offset_bytes = (bi * n + i) * x_page});
                }
                if constexpr (has_y) {
                    noc.async_read(s_y, cby, y_page, {.page_id = r * Ct + c + bi}, {.offset_bytes = bi * y_page});
                }
            }
            noc.async_read_barrier();
            cbx.push_back(nb * n);
            if constexpr (has_y) {
                cby.push_back(nb);
            }
            next_batch = p + nb;
        }
#else
        cbx.reserve_back(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_read(s_x, cbx, x_page, {.page_id = (r * n + i) * Ct + c}, {.offset_bytes = i * x_page});
        }
        if constexpr (has_y) {
            cby.reserve_back(1);
            noc.async_read(s_y, cby, y_page, {.page_id = r * Ct + c}, {.offset_bytes = 0});
        }
        noc.async_read_barrier();
        cbx.push_back(n);
        if constexpr (has_y) {
            cby.push_back(1);
        }
#endif
    }
}
