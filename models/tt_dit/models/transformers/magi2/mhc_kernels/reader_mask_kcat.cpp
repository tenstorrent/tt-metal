// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 masked K-concatenation (eltwise_kernel.mask_kcat): out[t, k*C + c] = x[t, c] if row t is of modality k, else
// 0 (MagiLinear's concat([x * mask_k for k]) with 0/1 masks). Per position p = r * Ct + c it pushes the M output
// tiles (k = 0 .. M-1) to CB_OUT: a row-tile whose rows all share modality k gets x's tile in slot k (read straight
// from DRAM) and zero tiles elsewhere; a mixed row-tile is built row by row. A row's modality is the fp32 mask that
// is nonzero there (mask row-tile r % RTM). Data movement only.
//
// bf16 tile layout: datum (t, c) at halfword ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16; a face row of
// 16 halfwords is 8 words.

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
constexpr uint32_t FP = 4096, BP = 2048;
// scratch: masks (fp32) at 0 .. 2, then x (bf16) and a zero bf16 tile
constexpr uint32_t OFF_X = 3 * FP, OFF_ZERO = 3 * FP + BP, RAW_TILES = 5;  // in fp32 pages (rounded up)
// a52 (A52_REMAP): output row-tile r comes from source row-tile D0 + r (r < N0) or D1 + r - N0 (x and masks), i.e.
// the K-concat of two row-tile ranges of x without slicing them out first
#ifdef A52_REMAP
FORCE_INLINE uint32_t src_row(uint32_t r) { return r < A52_N0 ? A52_D0 + r : A52_D1 + (r - A52_N0); }
#else
FORCE_INLINE uint32_t src_row(uint32_t r) { return r; }
#endif
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t m0_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t m1_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m2_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(1);
    constexpr uint32_t M = get_compile_time_arg_val(2);
    constexpr uint32_t Ct = get_compile_time_arg_val(3);
    constexpr uint32_t RTM = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto m0_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();

    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_m0 = TensorAccessor(m0_args, m0_addr);
    const auto s_m1 = TensorAccessor(m1_args, m1_addr);
    const auto s_m2 = TensorAccessor(m2_args, m2_addr);

    Noc noc;
    CircularBuffer cbo(cb_out), cbraw(cb_raw);
    cbraw.reserve_back(RAW_TILES);
    const uint32_t raw = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + OFF_ZERO);
    for (uint32_t i = 0; i < BP / 4; ++i) {
        zero[i] = 0;
    }
    const uint64_t zero_noc = get_noc_addr(raw + OFF_ZERO);
    volatile tt_l1_ptr uint32_t* xs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + OFF_X);

    uint8_t code[32] = {0};
    uint32_t ucode = 0;  // < M: every row modality ucode; M: none; 0xFF: mixed
    uint32_t cur_r = 0xFFFFFFFFu;
#if A46_RUNS
    A46RowRuns rr;
    rr.n = 0;
    (void)xs;
    (void)zero;
#endif
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t xp = src_row(r) * Ct + (p - r * Ct);  // x's page (p without A52_REMAP)
        if (r != cur_r) {
            const uint32_t rm = src_row(r) % RTM;
            noc.async_read(s_m0, cbraw, FP, {.page_id = rm}, {.offset_bytes = 0});
            if constexpr (M > 1) {
                noc.async_read(s_m1, cbraw, FP, {.page_id = rm}, {.offset_bytes = FP});
            }
            if constexpr (M > 2) {
                noc.async_read(s_m2, cbraw, FP, {.page_id = rm}, {.offset_bytes = 2 * FP});
            }
            noc.async_read_barrier();
            for (uint32_t t = 0; t < 32; ++t) {
                uint8_t cd = M;
                for (uint32_t k = 0; k < M; ++k) {
                    volatile tt_l1_ptr uint32_t* mk = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + k * FP);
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
            cur_r = r;
        }

        cbo.reserve_back(M);
        const uint32_t out_base = get_write_ptr(cb_out);
        if (ucode != 0xFF) {
            for (uint32_t k = 0; k < M; ++k) {
                if (k == ucode) {
                    noc.async_read(s_x, cbo, BP, {.page_id = xp}, {.offset_bytes = k * BP});
                } else {
                    noc_async_read(zero_noc, out_base + k * BP, BP);
                }
            }
            noc.async_read_barrier();
            noc_async_read_barrier();
        } else {
            noc.async_read(s_x, cbraw, BP, {.page_id = xp}, {.offset_bytes = OFF_X});
            noc.async_read_barrier();
#if A46_RUNS
            for (uint32_t k = 0; k < M; ++k) {
                for (uint32_t i = 0; i < rr.n; ++i) {
                    a46_copy_run<32>(rr.code[i] == k ? raw + OFF_X : raw + OFF_ZERO, out_base + k * BP, rr.start[i],
                                     rr.end[i]);
                }
            }
            noc_async_read_barrier();
#else
            for (uint32_t k = 0; k < M; ++k) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_base + k * BP);
                for (uint32_t t = 0; t < 32; ++t) {
                    // row t: two face rows of 8 words each
                    const uint32_t b0 = (((t >> 4) * 2) * 256 + (t & 15) * 16) >> 1;
                    volatile tt_l1_ptr uint32_t* src = code[t] == k ? xs : zero;
                    for (uint32_t j = 0; j < 8; ++j) {
                        dst[b0 + j] = src[b0 + j];
                        dst[b0 + 128 + j] = src[b0 + 128 + j];
                    }
                }
            }
#endif
        }
        cbo.push_back(M);
    }
}
