// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC pre mix + the sublayer's RMSNorm (mhc_mix.mhc_mix_norm), writer. Per row tile r: the compute kernel's
// row sums of squares (CB_SS, column 0) broadcast over the 32 columns into CB_RB (as reader_norm_apply.cpp; the compute
// kernel makes the rsqrt) and CB_FLAG (1: a mixed row tile); then per block of BLOCK column tiles the weight tiles
// into CB_W (as reader_norm_apply.cpp: the weight is pre-broadcast, [32 * M, C] fp32, tile row k = modality k's weight
// in every row; a row tile of one modality k gets only the weight row, row 0 of faces 0 and 1 of page k * CT + c,
// broadcast over the rows by the compute kernel; rows of no modality zeros; mixed row tiles are built from row runs.
// A row's modality: the mask (fp32 [.., Rm, 1], row tile r % RTM) nonzero there), and the block's normed tiles from
// CB_OUT to out page r * CT + c.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"
#include "row_runs.hpp"
#include "api/debug/kernel_profiler.hpp"

namespace {
FORCE_INLINE uint32_t tile_word(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
constexpr uint32_t FP = 4096;  // fp32 tile bytes
// scratch slots (fp32 tiles) in CB_RAW
constexpr uint32_t S_MASK = 0, S_W = 3, S_ZERO = 6, S_COUNT = 7;
}  // namespace

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t wb_addr = get_common_arg_val<uint32_t>(1);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr uint32_t cb_ss = get_compile_time_arg_val(1);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(2);
    constexpr uint32_t cb_w = get_compile_time_arg_val(3);
    constexpr uint32_t CT = get_compile_time_arg_val(4);
    constexpr uint32_t BLOCK = get_compile_time_arg_val(5);
    constexpr uint32_t cb_flag = get_compile_time_arg_val(6);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(7);
    constexpr uint32_t M = get_compile_time_arg_val(8);  // modalities (1 without masks)
    constexpr uint32_t RTM = get_compile_time_arg_val(9);  // row tiles of the masks
    constexpr bool has_masks = get_compile_time_arg_val(10) != 0;
    constexpr auto out_args = TensorAccessorArgs<11>();
    constexpr auto wb_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto m0_args = TensorAccessorArgs<wb_args.next_compile_time_args_offset()>();
    constexpr auto m1_args = TensorAccessorArgs<m0_args.next_compile_time_args_offset()>();
    constexpr auto m2_args = TensorAccessorArgs<m1_args.next_compile_time_args_offset()>();

    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const uint32_t w_page = get_local_cb_interface(cb_w).fifo_page_size;
    const auto s_out = TensorAccessor(out_args, out_addr);
    const auto s_wb = TensorAccessor(wb_args, wb_addr);
    const auto s_m0 = TensorAccessor(m0_args, get_common_arg_val<uint32_t>(2));
    const auto s_m1 = TensorAccessor(m1_args, get_common_arg_val<uint32_t>(3));
    const auto s_m2 = TensorAccessor(m2_args, get_common_arg_val<uint32_t>(4));

    Noc noc;
    CircularBuffer cbo(cb_out), cbss(cb_ss), cbrb(cb_rb), cbw(cb_w), cbflag(cb_flag), cbraw(cb_raw);

    // private scratch: reserved once, never pushed
    cbraw.reserve_back(S_COUNT);
    const uint32_t raw = get_write_ptr(cb_raw);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(raw + S_ZERO * FP);
    for (uint32_t i = 0; i < 1024; ++i) {
        zero[i] = 0;
    }
    const uint64_t zero_noc = get_noc_addr(raw + S_ZERO * FP);

    uint8_t code[32] = {0};
    RowRuns rr;
    rr.n = 0;
    for (uint32_t r = start; r < start + count; ++r) {
        DeviceZoneScopedN("MNW-ROW");  // device-profiler zone (no-op without the profiler)
        uint32_t ucode = 0;  // < M: every row modality ucode; M: no row has a modality; 0xFF: mixed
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
            if (ucode == 0xFF) {
                make_row_runs(code, rr);
            }
        }
        cbflag.reserve_back(1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_flag)) = ucode == 0xFF ? 1 : 0;
        cbflag.push_back(1);

        cbss.wait_front(1);
        cbrb.reserve_back(1);
        {
            volatile tt_l1_ptr uint32_t* ss = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_ss));
            volatile tt_l1_ptr uint32_t* rb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_rb));
            for (uint32_t t = 0; t < 32; ++t) {
                const uint32_t v = ss[tile_word(t, 0)];
                const uint32_t b0 = ((t >> 4) * 2) * 256 + (t & 15) * 16;
                for (uint32_t j = 0; j < 16; ++j) {
                    rb[b0 + j] = v;
                    rb[b0 + 256 + j] = v;
                }
            }
        }
        cbrb.push_back(1);
        cbss.pop_front(1);

        for (uint32_t c0 = 0; c0 < CT; c0 += BLOCK) {
            cbw.reserve_back(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                const uint32_t c = c0 + b;
                const uint32_t w_dst = get_write_ptr(cb_w) + b * w_page;
                if (ucode < M) {
                    noc_async_read(s_wb.get_noc_addr(ucode * CT + c, 0), w_dst, 64);
                    noc_async_read(s_wb.get_noc_addr(ucode * CT + c, 1024), w_dst + 1024, 64);
                } else if (ucode == M) {
                    noc_async_read(zero_noc, w_dst, 64);
                    noc_async_read(zero_noc, w_dst + 1024, 64);
                } else {
                    for (uint32_t k = 0; k < M; ++k) {
                        noc.async_read(s_wb, cbraw, FP, {.page_id = k * CT + c}, {.offset_bytes = (S_W + k) * FP});
                    }
                    noc.async_read_barrier();
                    for (uint32_t i = 0; i < rr.n; ++i) {
                        const uint32_t k = rr.code[i];
                        const uint32_t src = k < M ? raw + (S_W + k) * FP : raw + S_ZERO * FP;
                        copy_row_run<64>(src, w_dst, rr.start[i], rr.end[i]);
                    }
                    noc_async_read_barrier();
                }
            }
            noc_async_read_barrier();
            cbw.push_back(BLOCK);
            cbo.wait_front(BLOCK);
            for (uint32_t b = 0; b < BLOCK; ++b) {
                noc.async_write(cbo, s_out, out_page, {.offset_bytes = b * out_page}, {.page_id = r * CT + c0 + b});
            }
            noc.async_write_barrier();
            cbo.pop_front(BLOCK);
        }
    }
}
