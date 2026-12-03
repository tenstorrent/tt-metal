// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC post mix + the new streams' statistics (mhc_stats.mhc_post_stats). Core (q, j) owns column chunk q (CC
// column tiles of each stream) and the row tiles r = j, j + J, ... Once: the phi rows of its chunk, in the compute
// kernel's order (o, cl, w): page ((o * CT + q * CC + cl) * WT + w). Per row tile: the coefficient column tiles (as
// reader_mhc_mix.cpp: h_res row-major from `comb`, then h_post from `post` at column POST_OFF); per column c of the
// chunk: the N stream tiles x[r, i, c] and y[r, c].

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
    constexpr uint32_t N_COMB = N * N;
    constexpr uint32_t N_COEF = N_COMB + N;

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    const uint32_t q = core_i / J, j = core_i - (core_i / J) * J;
#if MHC_ROT
    // a42 "postrot": the unit's columns in an order rotated per core ((cl + q / 2) % CC), so the cores that run in
    // step (same rows) hit different DRAM banks (pages of one column differ by multiples of CT); data order only
#define MHC_ROTC(cl) (((cl) + (q >> 1)) % CC)
#else
#define MHC_ROTC(cl) (cl)
#endif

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

#if MHC_RMAJOR
    // a42 "postrm": units u = r * NQ + q dealt in order (compute_mhc_post_stats.cpp); each unit's phi chunk at slot s,
    // the coefficient column tiles once per row tile, then the unit's stream / y tiles
    {
        constexpr uint32_t UBASE = MHC_TOTAL / MHC_NCORES, UREM = MHC_TOTAL % MHC_NCORES;
        const uint32_t ucount = UBASE + (core_i < UREM ? 1 : 0);
        const uint32_t ustart = core_i * UBASE + (core_i < UREM ? core_i : UREM);
        constexpr uint32_t KCW = N * CC * WT;
        cbphi.reserve_back(ucount * KCW);
        for (uint32_t s = 0; s < ucount; ++s) {
            const uint32_t qq = (ustart + s) % MHC_NQ;
            for (uint32_t o = 0; o < N; ++o) {
                for (uint32_t cl = 0; cl < CC; ++cl) {
                    for (uint32_t w = 0; w < WT; ++w) {
                        noc.async_read(s_phi, cbphi, phi_page, {.page_id = (o * CT + qq * CC + cl) * WT + w},
                                       {.offset_bytes = (s * KCW + (o * CC + cl) * WT + w) * phi_page});
                    }
                }
            }
        }
        noc.async_read_barrier();
        cbphi.push_back(ucount * KCW);
        cbraw.reserve_back(2);  // private scratch, never pushed
        const uint32_t rbase = get_write_ptr(cb_raw);
        volatile tt_l1_ptr uint16_t* cw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rbase);
        volatile tt_l1_ptr uint16_t* pw = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(rbase + raw_page);
        bool zeroed = false;
        uint32_t cur_r = 0xFFFFFFFFu;
        for (uint32_t s = 0; s < ucount; ++s) {
            const uint32_t u = ustart + s;
            const uint32_t r = u / MHC_NQ, qq = u - r * MHC_NQ;
            if (r != cur_r) {
                noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = 0});
                noc.async_read(s_post, cbraw, raw_page, {.page_id = r}, {.offset_bytes = raw_page});
                noc.async_read_barrier();
                cbcol.reserve_back(N_COEF);
                const uint32_t col_base = get_write_ptr(cb_col);
                if (!zeroed) {
                    noc.async_write_zeros(cbcol, N_COEF * col_page);
                    noc.write_zeros_l1_barrier();
                    zeroed = true;
                }
                for (uint32_t k = 0; k < N_COEF; ++k) {
                    volatile tt_l1_ptr uint16_t* src = (k < N_COMB) ? cw : pw;
                    const uint32_t kc = (k < N_COMB) ? k : k - N_COMB + POST_OFF;
                    volatile tt_l1_ptr uint16_t* dst =
                        reinterpret_cast<volatile tt_l1_ptr uint16_t*>(col_base + k * col_page);
                    for (uint32_t t = 0; t < 32; ++t) {
                        dst[tile_word(t, 0)] = src[tile_word(t, kc)];
                    }
                }
                cbcol.push_back(N_COEF);
                cur_r = r;
            }
            for (uint32_t cl = 0; cl < CC; ++cl) {
                const uint32_t c = qq * CC + cl;
                cbx.reserve_back(N);
                for (uint32_t i = 0; i < N; ++i) {
                    noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + i) * CT + c}, {.offset_bytes = i * x_page});
                }
                cby.reserve_back(1);
                noc.async_read(s_y, cby, y_page, {.page_id = r * CT + c}, {.offset_bytes = 0});
                noc.async_read_barrier();
                cbx.push_back(N);
                cby.push_back(1);
            }
        }
        (void)q;
        (void)j;
        return;
    }
#endif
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
#if MHC_PHILATE
    // a42 "postpl": phi read after the first unit's stream tiles (the compute kernel needs it only at the first
    // unit's statistics), so its 64 KB+ per core do not delay the first mix
    bool phi_done = false;
#else
    read_phi();
#endif

    cbraw.reserve_back(2);  // private scratch, never pushed
    const uint32_t raw_base = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint16_t* comb_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base);
    volatile tt_l1_ptr uint16_t* post_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw_base + raw_page);

    bool col_zeroed = false;
    for (uint32_t r = j; r < RT; r += J) {
        noc.async_read(s_comb, cbraw, raw_page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read(s_post, cbraw, raw_page, {.page_id = r}, {.offset_bytes = raw_page});
        noc.async_read_barrier();
#if MHC_V3
        // a42 "postv3": 6 compact bf16 coefficient tiles (magi_post_v3_sfpu.hpp): tile 3 h + m, m = 0 / 1: h_res row
        // o = 2 h + m (coefficient k = i), m = 2: h_post of outputs 2 h, 2 h + 1 (k = 0, 1; k = 2, 3 zero); element
        // (t, c) = coefficient k = 2 (c / 16) + c % 2 of row t, written as 32-bit pairs (c even, c odd)
        static_assert(N == 4, "MHC_V3: 4 streams");
        cbcol.reserve_back(6);
        {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_col));
            for (uint32_t m = 0; m < 6; ++m) {
                const uint32_t h = m / 3, mm = m - 3 * (m / 3);
                for (uint32_t t = 0; t < 32; ++t) {
                    for (uint32_t fc = 0; fc < 2; ++fc) {
                        uint32_t lo = 0, hi = 0;
                        if (mm < 2) {
                            const uint32_t kc = (2 * h + mm) * N + 2 * fc;
                            lo = comb_w[tile_word(t, kc)];
                            hi = comb_w[tile_word(t, kc + 1)];
                        } else if (fc == 0) {
                            lo = post_w[tile_word(t, POST_OFF + 2 * h)];
                            hi = post_w[tile_word(t, POST_OFF + 2 * h + 1)];
                        }
                        const uint32_t word = lo | (hi << 16);
                        const uint32_t base = m * 512 + ((t >> 4) * 2 + fc) * 128 + (t & 15) * 8;
                        for (uint32_t w = 0; w < 8; ++w) {
                            dst[base + w] = word;
                        }
                    }
                }
            }
        }
        cbcol.push_back(6);
        (void)col_zeroed;
        (void)col_page;
#elif MHC_V2
        // a36: one compact coefficient tile (magi_post_v2_sfpu.hpp): coefficient k of token t at plane k, lane
        // l = 8 (t % 4) + t / 4, element (k / 8) * 256 + (((k % 8) / 2) * 4 + l / 8) * 16 + 2 (l % 8) + k % 2
        cbcol.reserve_back(1);
        {
            volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(cb_col));
            for (uint32_t t = 0; t < 32; ++t) {
                const uint32_t l = 8 * (t & 3) + (t >> 2);
                for (uint32_t k = 0; k < N_COEF; ++k) {
                    volatile tt_l1_ptr uint16_t* src = (k < N_COMB) ? comb_w : post_w;
                    const uint32_t kc = (k < N_COMB) ? k : k - N_COMB + POST_OFF;
                    dst[(k >> 3) * 256 + (((k & 7) >> 1) * 4 + (l >> 3)) * 16 + 2 * (l & 7) + (k & 1)] =
                        src[tile_word(t, kc)];
                }
            }
        }
        cbcol.push_back(1);
        (void)col_zeroed;
        (void)col_page;
#else
        cbcol.reserve_back(N_COEF);
        const uint32_t col_base = get_write_ptr(cb_col);
        if (!col_zeroed) {
            noc.async_write_zeros(cbcol, N_COEF * col_page);
            noc.write_zeros_l1_barrier();
            col_zeroed = true;
        }
        for (uint32_t k = 0; k < N_COEF; ++k) {
            volatile tt_l1_ptr uint16_t* src = (k < N_COMB) ? comb_w : post_w;
            const uint32_t kc = (k < N_COMB) ? k : k - N_COMB + POST_OFF;
            volatile tt_l1_ptr uint16_t* dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(col_base + k * col_page);
            for (uint32_t t = 0; t < 32; ++t) {
                dst[tile_word(t, 0)] = src[tile_word(t, kc)];
            }
        }
        cbcol.push_back(N_COEF);
#endif

#if MHC_PRB
        // a42 "postrb": the unit's CC column positions under one read barrier (CB_X / CB_Y hold two units)
        cbx.reserve_back(CC * N);
        cby.reserve_back(CC);
        for (uint32_t cl = 0; cl < CC; ++cl) {
            const uint32_t c = q * CC + MHC_ROTC(cl);
            for (uint32_t i = 0; i < N; ++i) {
                noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + i) * CT + c},
                               {.offset_bytes = (cl * N + i) * x_page});
            }
            noc.async_read(s_y, cby, y_page, {.page_id = r * CT + c}, {.offset_bytes = cl * y_page});
        }
        noc.async_read_barrier();
        cbx.push_back(CC * N);
        cby.push_back(CC);
        if (false)
#endif
        for (uint32_t cl = 0; cl < CC; ++cl) {
            const uint32_t c = q * CC + MHC_ROTC(cl);
            cbx.reserve_back(N);
            for (uint32_t i = 0; i < N; ++i) {
                noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + i) * CT + c}, {.offset_bytes = i * x_page});
            }
            cby.reserve_back(1);
            noc.async_read(s_y, cby, y_page, {.page_id = r * CT + c}, {.offset_bytes = 0});
            noc.async_read_barrier();
            cbx.push_back(N);
            cby.push_back(1);
        }
#if MHC_PHILATE
        if (!phi_done) {
            read_phi();
            phi_done = true;
        }
#endif
    }
#if MHC_PHILATE
    if (!phi_done) {  // (no units on this core: the compute kernel still waits for phi once)
        read_phi();
    }
#endif
}
