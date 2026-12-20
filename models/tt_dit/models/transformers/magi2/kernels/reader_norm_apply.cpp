// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 RMSNorm apply (eltwise_kernel.norm_apply): per position p = r * Ct + c (row-tile r, column-tile c) supplies
//   CB_X: x[r, c] (bf16), CB_W: the weight tile of each row's modality (fp32; zeros for rows of no modality),
// and per row-tile (once, before its first position) CB_RB: the row sums of squares ss[r] (column 0 of common arg 1)
// broadcast over the 32 columns (fp32; the compute kernel makes the rsqrt), and CB_FLAG: 1 for a mixed row-tile.
// SS_PARTS > 1: ss is [1, SS_PARTS, R, 1] partial sums; CB_RB gets each part's tile r (page t * RT + r), broadcast,
// in part order (the compute kernel sums them).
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
#include "work_split.hpp"
#if MIX_ROW_RUNS
#include "row_runs.hpp"
#endif

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;  // fp32 tile bytes
// scratch slots (fp32 tiles) in CB_RAW
// (parts 1 .. SS_PARTS - 1 of ss at slots S_RS_MORE ...)
constexpr uint32_t S_MASK = 0, S_RS = 3, S_W = 4, S_ZERO = 7, S_RS_MORE = 8;
}  // namespace

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t rs_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t wb_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t m0_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t m1_addr = get_common_arg_val<uint32_t>(4);
    const uint32_t m2_addr = get_common_arg_val<uint32_t>(5);
    const auto [start_pos, num_pos] = core_work();

    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(1);
    constexpr uint32_t cb_w = get_compile_time_arg_val(2);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(3);
    constexpr uint32_t M = get_compile_time_arg_val(4);  // modalities (1 without masks)
    constexpr uint32_t Ct = get_compile_time_arg_val(5);
    constexpr uint32_t RTM = get_compile_time_arg_val(6);  // row-tiles of the masks
    constexpr bool has_masks = get_compile_time_arg_val(7) != 0;
    constexpr uint32_t SS_PARTS = get_compile_time_arg_val(8);
    constexpr uint32_t RT = get_compile_time_arg_val(9);  // row-tiles of x (pages of one ss part)
    constexpr uint32_t S_COUNT = S_RS_MORE + SS_PARTS - 1;
    constexpr auto x_args = TensorAccessorArgs<10>();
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
    constexpr uint32_t cb_flag = NA_CB_FLAG;
    CircularBuffer cbflag(cb_flag);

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
#if MIX_ROW_RUNS
    RowRuns rr;
    rr.n = 0;
#endif
    for (uint32_t p = start_pos; p < start_pos + num_pos; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p - r * Ct;

        if (r != cur_r) {
            noc.async_read(s_rs, cbraw, FP, {.page_id = r}, {.offset_bytes = S_RS * FP});
            for (uint32_t t = 1; t < SS_PARTS; ++t) {
                noc.async_read(s_rs, cbraw, FP, {.page_id = t * RT + r}, {.offset_bytes = (S_RS_MORE + t - 1) * FP});
            }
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
#if MIX_ROW_RUNS
                if (ucode == 0xFF) {
                    make_row_runs(code, rr);
                }
#endif
            } else {
                ucode = 0;
            }
            // rs (each part) broadcast over the columns
            cbrb.reserve_back(SS_PARTS);
            for (uint32_t part = 0; part < SS_PARTS; ++part) {
                const uint32_t slot = part == 0 ? S_RS : S_RS_MORE + part - 1;
                volatile tt_l1_ptr uint32_t* rs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + slot * FP);
                volatile tt_l1_ptr uint32_t* rb =
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rb) + part * FP);
                for (uint32_t t = 0; t < 32; ++t) {
                    const uint32_t v = rs[tile_word(t, 0)];
                    const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                    for (uint32_t j = 0; j < 16; ++j) {
                        rb[b0 + j] = v;
                        rb[b0 + 256 + j] = v;
                    }
                }
            }
            cbrb.push_back(SS_PARTS);
            cbflag.reserve_back(1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flag)) = ucode == 0xFF ? 1 : 0;
            cbflag.push_back(1);
            cur_r = r;
        }

        cbw.reserve_back(1);
        const uint32_t w_dst = get_write_ptr(cb_w);
        // one modality (or none): only the weight row, row 0 of faces 0 and 1 (64 bytes each); compute broadcasts it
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
#if MIX_ROW_RUNS
            for (uint32_t i = 0; i < rr.n; ++i) {
                const uint32_t k = rr.code[i];
                copy_row_run<64>(k < M ? raw + (S_W + k) * FP : raw + S_ZERO * FP, w_dst, rr.start[i], rr.end[i]);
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
        cbx.reserve_back(1);
        noc.async_read(s_x, cbx, x_page, {.page_id = p}, {.offset_bytes = 0});
        noc.async_read_barrier();
        noc_async_read_barrier();
        cbw.push_back(1);
        cbx.push_back(1);
    }
}
