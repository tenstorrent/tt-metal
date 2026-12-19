// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC coefficients (mhc_stats.mhc_coef): per row tile r, h (fp32) and hp (bf16) to page r.
// MHC_SK (mhc_fincoef with the Sinkhorn): the rearranged logits are not written but handed back to the compute
// kernel as the Sinkhorn's two half token-tiles (reader_mhc_sinkhorn.cpp's SK_ROW_MAX layout: rows 16 u ... 16 u + 15
// in face 0 of a CB_IN_CP page, their row maxima in column 0 of a CB_IN_MM page), and its bf16 output (unit u in
// faces 0 / 1 of a CB_OUT page) goes to faces 2 u, 2 u + 1 of the third output (h_res) page r.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t hp_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_h = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hp = get_compile_time_arg_val(1);
    constexpr auto h_args = TensorAccessorArgs<3>();
    constexpr auto hp_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const auto [start, count] = core_work();

    const uint32_t h_page = get_local_cb_interface(cb_h).fifo_page_size;
    const uint32_t hp_page = get_local_cb_interface(cb_hp).fifo_page_size;
    const auto s_h = TensorAccessor(h_args, h_addr);
    const auto s_hp = TensorAccessor(hp_args, hp_addr);
    Noc noc;
    CircularBuffer cbh(cb_h), cbhp(cb_hp);
    // the Sinkhorn logits tile (fp32, columns 8-23) moved to columns 0-15, zeros in 16-31 (MHCSinkhorn's slice
    // and zero pad), written to hr page r
    constexpr uint32_t cb_hr = get_compile_time_arg_val(2);
    constexpr auto hr_args = TensorAccessorArgs<hp_args.next_compile_time_args_offset()>();
    const uint32_t hr_addr = get_common_arg_val<uint32_t>(2);
    const auto s_hr = TensorAccessor(hr_args, hr_addr);
    CircularBuffer cbhr(cb_hr);
#ifdef MHC_SK
    constexpr uint32_t cb_in_mm = get_compile_time_arg_val(hr_args.next_compile_time_args_offset());
    constexpr uint32_t cb_in_cp = get_compile_time_arg_val(hr_args.next_compile_time_args_offset() + 1);
    constexpr uint32_t cb_sk = get_compile_time_arg_val(hr_args.next_compile_time_args_offset() + 2);
    constexpr uint32_t FACE = 1024;  // fp32 face bytes
    CircularBuffer cbmm(cb_in_mm), cbcp(cb_in_cp), cbsk(cb_sk);
    const uint32_t sk_half = get_local_cb_interface(cb_sk).fifo_page_size / 2;  // two bf16 faces
    // the input pages' other faces are zeroed once and never written again
    cbmm.reserve_back(2);
    cbcp.reserve_back(2);
    {
        volatile tt_l1_ptr uint32_t* za = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_in_mm));
        volatile tt_l1_ptr uint32_t* zb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_in_cp));
        for (uint32_t i = 0; i < 2 * FACE; ++i) {
            za[i] = 0;
            zb[i] = 0;
        }
    }
#endif
    for (uint32_t r = start; r < start + count; ++r) {
        cbh.wait_front(1);
        noc.async_write(cbh, s_h, h_page, {.offset_bytes = 0}, {.page_id = r});
        cbhp.wait_front(1);
        noc.async_write(cbhp, s_hp, hp_page, {.offset_bytes = 0}, {.page_id = r});
        cbhr.wait_front(1);
        {
            // fp32 tile: faces (0, 1) = rows 0-15, (2, 3) = rows 16-31; face 0 / 2 = columns 0-15, 1 / 3 = 16-31
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hr));
            for (uint32_t hf = 0; hf < 2; ++hf) {
                volatile tt_l1_ptr uint32_t* lo = t + (2 * hf) * 256;
                volatile tt_l1_ptr uint32_t* hi = lo + 256;
                for (uint32_t row = 0; row < 16; ++row) {
                    for (uint32_t c = 0; c < 8; ++c) {
                        lo[row * 16 + c] = lo[row * 16 + 8 + c];  // columns 8-15 -> 0-7
                        lo[row * 16 + 8 + c] = hi[row * 16 + c];  // columns 16-23 -> 8-15
                    }
                    for (uint32_t c = 0; c < 16; ++c) {
                        hi[row * 16 + c] = 0;  // columns 16-31 -> 0
                    }
                }
            }
        }
#ifdef MHC_SK
        {
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_hr));
            for (uint32_t u = 0; u < 2; ++u) {
                cbmm.reserve_back(1);
                cbcp.reserve_back(1);
                volatile tt_l1_ptr uint32_t* src = t + (2 * u) * 256;
                auto* cp = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_in_cp));
                auto* mx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_in_mm));
                for (uint32_t row = 0; row < 16; ++row) {
                    // fp32 order on the bit patterns, negative values reversed (reader_mhc_sinkhorn.cpp)
                    uint32_t best = src[row * 16], best_key = (best & 0x80000000u) ? ~best : (best | 0x80000000u);
                    cp[row * 16] = best;
                    for (uint32_t c = 1; c < 16; ++c) {
                        const uint32_t b = src[row * 16 + c];
                        cp[row * 16 + c] = b;
                        const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
                        if (key > best_key) {
                            best_key = key;
                            best = b;
                        }
                    }
                    mx[row * 16] = best;
                }
                cbmm.push_back(1);
                cbcp.push_back(1);
            }
        }
        noc.async_write_barrier();
        cbh.pop_front(1);
        cbhp.pop_front(1);
        cbhr.pop_front(1);
        for (uint32_t u = 0; u < 2; ++u) {
            cbsk.wait_front(1);
            noc_async_write(get_read_ptr(cb_sk), s_hr.get_noc_addr(r, u * sk_half), sk_half);
            noc_async_write_barrier();
            cbsk.pop_front(1);
        }
#else
        noc.async_write(cbhr, s_hr, h_page, {.offset_bytes = 0}, {.page_id = r});
        noc.async_write_barrier();
        cbh.pop_front(1);
        cbhp.pop_front(1);
        cbhr.pop_front(1);
#endif
    }
}
