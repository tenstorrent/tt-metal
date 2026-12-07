// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 RMSNorm apply (eltwise_kernel.norm_apply): per position p = r * Ct + c (row-tile r, column-tile c) supplies
//   CB_X: x[r, c] (bf16), CB_W: the weight tile of each row's modality (fp32; zeros for rows of no modality),
// and per row-tile (once, before its first position) CB_RB: rs[r] broadcast over the 32 columns (fp32).
// The weight comes pre-broadcast ([32 * M, C] fp32, tile row k = modality k's weight in every row); a row-tile whose
// rows all share one modality reads that tile directly, mixed row-tiles are built row by row. A row's modality is
// the mask (fp32 [.., Rm, 1], row-tile r % RTM) that is nonzero there.
//
// fp32 tile layout (32x32, 4 faces of 16x16, row-major within a face): datum (t, c) sits at word
// ((t / 16) * 2 + c / 16) * 256 + (t % 16) * 16 + c % 16.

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
// scratch slots (fp32 tiles) in CB_RAW
constexpr uint32_t S_MASK = 0, S_RS = 3, S_W = 4, S_ZERO = 7, S_COUNT = 8;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rs_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m0_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t m1_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t m2_addr = get_common_arg_val<uint32_t>(5);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t num_pos = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start_pos = core_i * BASE + (core_i < REM ? core_i : REM);

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(3);
    constexpr uint32_t M = get_compile_time_arg_val(4);  // modalities (1 without masks)
    constexpr uint32_t Ct = get_compile_time_arg_val(5);
    constexpr uint32_t RTM = get_compile_time_arg_val(6);  // row-tiles of the masks
    constexpr bool has_masks = get_compile_time_arg_val(7) != 0;
    constexpr auto x_args = TensorAccessorArgs<8>();
    constexpr auto rs_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    constexpr auto wb_args = TensorAccessorArgs<rs_args.next_compile_time_args_offset()>();
    constexpr auto m0_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();

    const uint32_t x_page = get_local_cb_interface(cb_x).fifo_page_size;
    const auto s_x = TensorAccessor(x_args, x_addr);
    const auto s_rs = TensorAccessor(rs_args, rs_addr);
    const auto s_wb = TensorAccessor(wb_args, wb_addr);
    const auto s_m0 = TensorAccessor(m0_args, m0_addr);
    const auto s_m1 = TensorAccessor(m1_args, m1_addr);
    const auto s_m2 = TensorAccessor(m2_args, m2_addr);

    Noc noc;
    CircularBuffer cbx(cb_x), cbrb(cb_rb), cbw(cb_w), cbraw(cb_raw);
#if NA_WROW
    constexpr uint32_t cb_flag = NA_CB_FLAG;
    CircularBuffer cbflag(cb_flag);
#endif

    // private scratch: reserved once, never pushed
    cbraw.reserve_back(S_COUNT);
    const uint32_t raw = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + S_ZERO * FP);
    for (uint32_t i = 0; i < 1024; ++i) {
        zero[i] = 0;
    }
    const uint64_t zero_noc = get_noc_addr(raw + S_ZERO * FP);

    uint8_t code[32] = {0};
    uint32_t ucode = 0;  // < M: every row modality ucode; M: no row has a modality; 0xFF: mixed
    uint32_t cur_r = 0xFFFFFFFFu;
#if A46_RUNS
    A46RowRuns rr;
    rr.n = 0;
#endif
#ifndef NA_BATCH
#define NA_BATCH 1
#endif
    // a36 (NA_BATCH > 1): up to NA_BATCH positions of one row-tile per read barrier (CB_X / CB_W hold 2 batches)
    const uint32_t end_pos = start_pos + num_pos;
    uint32_t slot = 0;  // CB_X / CB_W write page (2 * NA_BATCH pages): a batch never wraps
    for (uint32_t p0 = start_pos; p0 < end_pos;) {
      uint32_t nb = NA_BATCH;
      if (nb > end_pos - p0) {
          nb = end_pos - p0;
      }
      if (nb > (p0 / Ct + 1) * Ct - p0) {
          nb = (p0 / Ct + 1) * Ct - p0;
      }
      if (nb > 2 * NA_BATCH - slot) {
          nb = 2 * NA_BATCH - slot;
      }
      slot = (slot + nb) % (2 * NA_BATCH);
      for (uint32_t bi = 0; bi < nb; ++bi) {
        const uint32_t p = p0 + bi;
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;

        if (r != cur_r) {
#if NA_PART
            // a36 "pmss": the NA_PART partial square-sum tiles of row-tile r (pages r * NA_PART + q) to the compute
            cbrb.reserve_back(NA_PART);
            for (uint32_t q = 0; q < NA_PART; ++q) {
                noc.async_read(s_rs, cbrb, FP, {.page_id = r * NA_PART + q}, {.offset_bytes = q * FP});
            }
#else
            noc.async_read(s_rs, cbraw, FP, {.page_id = r}, {.offset_bytes = S_RS * FP});
#endif
            if constexpr (has_masks) {
                const uint32_t rm = r % RTM;
                noc.async_read(s_m0, cbraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 0) * FP});
                if constexpr (M > 1) {
                    noc.async_read(s_m1, cbraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 1) * FP});
                }
                if constexpr (M > 2) {
                    noc.async_read(s_m2, cbraw, FP, {.page_id = rm}, {.offset_bytes = (S_MASK + 2) * FP});
                }
            }
            noc.async_read_barrier();
            if constexpr (has_masks) {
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
            } else {
                ucode = 0;
            }
#if NA_PART
            cbrb.push_back(NA_PART);
#else
            // rs broadcast over the columns
            cbrb.reserve_back(1);
            volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + S_RS * FP);
            volatile tt_l1_ptr uint32_t* rb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rb));
            for (uint32_t t = 0; t < 32; ++t) {
                const uint32_t v = rs[tile_word(t, 0)];
                const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    rb[b0 + j] = v;
                    rb[b0 + 256 + j] = v;
                }
            }
            cbrb.push_back(1);
#endif
#if NA_WROW
            cbflag.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flag)) = ucode == 0xFF ? 1 : 0;
            cbflag.push_back(1);
#endif
            cur_r = r;
        }

        if (bi == 0) {
            cbw.reserve_back(nb);
        }
        const uint32_t w_dst = get_write_ptr(cb_w) + bi * FP;
#if NA_WROW
        // one modality (or none): only the weight row, row 0 of faces 0 and 1 (64 bytes each); compute broadcasts it
        if (ucode < M) {
            const uint32_t page = ucode * Ct + c;
            noc_async_read(s_wb.get_noc_addr(page, 0), w_dst, 64);
            noc_async_read(s_wb.get_noc_addr(page, 1024), w_dst + 1024, 64);
        } else if (ucode == M) {
            noc_async_read(zero_noc, w_dst, 64);
            noc_async_read(zero_noc, w_dst + 1024, 64);
        } else
#else
        if (ucode < M) {
            noc.async_read(s_wb, cbw, FP, {.page_id = ucode * Ct + c}, {.offset_bytes = bi * FP});
        } else if (ucode == M) {
            noc_async_read(zero_noc, w_dst, FP);
        } else
#endif
        {
            for (uint32_t k = 0; k < M; ++k) {
                noc.async_read(s_wb, cbraw, FP, {.page_id = k * Ct + c}, {.offset_bytes = (S_W + k) * FP});
            }
            noc.async_read_barrier();
#if A46_RUNS
            for (uint32_t i = 0; i < rr.n; ++i) {
                const uint32_t k = rr.code[i];
                a46_copy_run<64>(k < M ? raw + (S_W + k) * FP : raw + S_ZERO * FP, w_dst, rr.start[i], rr.end[i]);
            }
            noc_async_read_barrier();
#else
            volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w_dst);
            for (uint32_t t = 0; t < 32; ++t) {
                volatile tt_l1_ptr uint32_t* src =
                    code[t] < M ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + (S_W + code[t]) * FP) : zero;
                const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    dst[b0 + j] = src[b0 + j];
                    dst[b0 + 256 + j] = src[b0 + 256 + j];
                }
            }
#endif
        }
        if (bi == 0) {
            cbx.reserve_back(nb);
        }
        noc.async_read(s_x, cbx, x_page, {.page_id = p}, {.offset_bytes = bi * x_page});
      }
      noc.async_read_barrier();
      noc_async_read_barrier();
      cbw.push_back(nb);
      cbx.push_back(nb);
      p0 += nb;
    }
}
