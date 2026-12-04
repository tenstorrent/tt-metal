// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a69 "pmn": the pre mix + the sublayer's pre-norm (row sum of squares, rsqrt, apply) in one op, one row-tile r per
// work unit (all Ct column tiles on one core, so the row sums keep compute_sumsq.cpp's order). Per unit:
//   CB_COL: the compact pre-mix coefficient tile of r (reader_mhc_mix.cpp's MHC_PRE_V3 layout),
//   CB_X:   per column tile c the 4 stream tiles x[r, i, c] (page (r * 4 + i) * Ct + c),
//   CB_FLAG (NA_WROW) / CB_W: then per column tile the weight (reader_norm_apply.cpp's code: weight row only for
//           row-tiles of one modality, the whole tile built from row runs for mixed ones).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#if A46_RUNS
#include "a46_runs.hpp"
#endif

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;  // fp32 tile bytes
// scratch slots (fp32 tiles) in CB_RAW; slot S_COMB holds the bf16 comb tile
constexpr uint32_t S_MASK = 0, S_COMB = 3, S_W = 4, S_ZERO = 7, S_COUNT = 8;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t comb_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m0_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t m1_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t m2_addr = get_common_arg_val<uint32_t>(5);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_units = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_unit = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_col = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(3);
    constexpr uint32_t M = get_compile_time_arg_val(4);
    constexpr uint32_t Ct = get_compile_time_arg_val(5);
    constexpr uint32_t RTM = get_compile_time_arg_val(6);
    constexpr bool has_masks = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t cb_flag = get_compile_time_arg_val(8);
    constexpr uint32_t comb_off = get_compile_time_arg_val(9);
    constexpr uint32_t XB = get_compile_time_arg_val(10);  // positions per read barrier
    constexpr auto x_args = TensorAccessorArgs<11>();
    constexpr auto comb_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<comb_args.next_compile_time_args_offset()>();
    constexpr auto m0_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();
    constexpr uint32_t N = 4;
    static_assert(Ct % XB == 0, "XB must divide Ct");

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_comb = TensorAccessor(comb_args, comb_addr);
    const auto s_wb = TensorAccessor(wb_args, wb_addr);
    const auto s_m0 = TensorAccessor(m0_args, m0_addr);
    const auto s_m1 = TensorAccessor(m1_args, m1_addr);
    const auto s_m2 = TensorAccessor(m2_args, m2_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cbcol(cb_col), cbw(cb_w), cbraw(cb_raw), cbflag(cb_flag);

    cbraw.reserve_back(S_COUNT);
    const uint32_t raw = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + S_ZERO * FP);
    for (uint32_t i = 0; i < 1024; ++i) {
        zero[i] = 0;
    }
    const uint64_t zero_noc = get_noc_addr(raw + S_ZERO * FP);
    volatile tt_l1_ptr uint16_t* comb_w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(raw + S_COMB * FP);

    uint8_t code[32] = {0};
#if A46_RUNS
    A46RowRuns rr;
    rr.n = 0;
#endif

    for (uint32_t r = start_unit; r < start_unit + num_units; ++r) {
        // the compact coefficient tile (reader_mhc_mix.cpp, MHC_PRE_V3)
        noc_async_read(s_comb.get_noc_addr(r, 0), raw + S_COMB * FP, 2048);
        noc_async_read_barrier();
        cbcol.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_col));
            for (uint32_t t = 0; t < 32; ++t) {
                for (uint32_t fc = 0; fc < 2; ++fc) {
                    const uint32_t lo = comb_w[tile_word(t, comb_off + 2 * fc)];
                    const uint32_t hi = comb_w[tile_word(t, comb_off + 2 * fc + 1)];
                    const uint32_t word = lo | (hi << 16);
                    const uint32_t base = ((t >> 4) * 2 + fc) * 128 + (t & 15) * 8;
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[base + w] = word;
                    }
                }
            }
        }
        cbcol.push_back(1);

        // phase 1: the stream tiles
        for (uint32_t c0 = 0; c0 < Ct; c0 += XB) {
            cbx.reserve_back(N * XB);
            for (uint32_t b = 0; b < XB; ++b) {
                for (uint32_t i = 0; i < N; ++i) {
                    noc.async_read(s_x, cbx, x_page, {.page_id = (r * N + i) * Ct + c0 + b},
                                   {.offset_bytes = (b * N + i) * x_page});
                }
            }
            noc.async_read_barrier();
            cbx.push_back(N * XB);
        }

        // phase 3: the row modalities and the weights (reader_norm_apply.cpp)
        uint32_t ucode = 0;
        if constexpr (has_masks) {
            const uint32_t rm = r % RTM;
            noc.async_read(s_m0, cbraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 0) * FP});
            if constexpr (M > 1) {
                noc.async_read(s_m1, cbraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 1) * FP});
            }
            if constexpr (M > 2) {
                noc.async_read(s_m2, cbraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 2) * FP});
            }
            noc.async_read_barrier();
            for (uint32_t t = 0; t < 32; ++t) {
                uint8_t cd = M;
                for (uint32_t k = 0; k < M; ++k) {
                    volatile tt_l1_ptr uint32_t* mk =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + (S_MASK + k) * FP);
                    if ((mk[tile_word(t, 0)] & 0x7FFFFFFFu) != 0) {
                        cd = k;
                    }
                }
                code[t] = cd;
            }
            ucode = code[0];
            for (uint32_t t = 1; t < 32; ++t) {
                if (code[t] != ucode) {
                    ucode = 0xFF;
                }
            }
#if A46_RUNS
            if (ucode == 0xFF) {
                a46_make_runs(code, rr);
            }
#endif
        }
        cbflag.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flag)) = ucode == 0xFF ? 1 : 0;
        cbflag.push_back(1);

        for (uint32_t c = 0; c < Ct; ++c) {
            cbw.reserve_back(1);
            const uint32_t w_dst = get_write_ptr(cb_w);
            if (ucode < M) {
                const uint32_t page = ucode * Ct + c;
                noc_async_read(s_wb.get_noc_addr(page, 0), w_dst, 64);
                noc_async_read(s_wb.get_noc_addr(page, 1024), w_dst + 1024, 64);
            } else if (ucode == M) {
                noc_async_read(zero_noc, w_dst, 64);
                noc_async_read(zero_noc, w_dst + 1024, 64);
            } else {
                for (uint32_t k = 0; k < M; ++k) {
                    noc.async_read(s_wb, cbraw, FP, {.page_id = k * Ct + c}, {.offset_bytes = (S_W + k) * FP});
                }
                noc.async_read_barrier();
#if A46_RUNS
                for (uint32_t i = 0; i < rr.n; ++i) {
                    const uint32_t k = rr.code[i];
                    a46_copy_run<64>(k < M ? raw + (S_W + k) * FP : raw + S_ZERO * FP, w_dst, rr.start[i], rr.end[i]);
                }
#else
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_dst);
                for (uint32_t t = 0; t < 32; ++t) {
                    volatile tt_l1_ptr uint32_t* src =
                        code[t] < M ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + (S_W + code[t]) * FP)
                                    : zero;
                    const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                    for (uint32_t j = 0; j < 16; ++j) {
                        dst[b0 + j] = src[b0 + j];
                        dst[b0 + 256 + j] = src[b0 + 256 + j];
                    }
                }
#endif
            }
            noc_async_read_barrier();
            cbw.push_back(1);
        }
    }
}
