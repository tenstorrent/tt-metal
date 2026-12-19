// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn reader: the column-sum and row-sum matrices (one fp32 tile each) once, then per unit the logits
// h (common arg 0) into cb_cp and the row maxima mx (common arg 3, [.., T, 1] fp32) into cb_mm; the compute kernel
// makes exp(h - mx) itself. A unit is half a token-tile: unit u = token-tile u / 2, its rows 16 * (u % 2) ... + 15
// (face 2 * (u % 2)) read into face 0 of the CB page; the CB pages' other faces are zeroed once here and never
// written again. SK_ROW_MAX: the row maxima are not read but made here from the logits (the max over columns
// 0 ... 15 of each row, column 0 of the cb_mm page; exact, as MHCSinkhorn.row_max).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

void kernel_main() {
    const uint32_t m_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t col_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t row_addr = get_common_arg_val<uint32_t>(2);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_mm = get_compile_time_arg_val(0);
    constexpr uint32_t cb_cp = get_compile_time_arg_val(1);
    constexpr uint32_t cb_k = get_compile_time_arg_val(2);
    constexpr auto m_args = TensorAccessorArgs<3>();
    constexpr auto col_args = TensorAccessorArgs<m_args.next_compile_time_args_offset()>();
    constexpr auto row_args = TensorAccessorArgs<col_args.next_compile_time_args_offset()>();

    const uint32_t page = get_local_cb_interface(cb_mm).fifo_page_size;
    const auto s_m = TensorAccessor(m_args, m_addr);
    const auto s_col = TensorAccessor(col_args, col_addr);
    const auto s_row = TensorAccessor(row_args, row_addr);

    Noc noc;
    CircularBuffer cbmm(cb_mm), cbcp(cb_cp), cbk(cb_k);

    cbk.reserve_back(2);
    noc.async_read(s_col, cbk, page, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(s_row, cbk, page, {.page_id = 0}, {.offset_bytes = page});
    noc.async_read_barrier();
    cbk.push_back(2);

    const auto s_mm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));

    constexpr uint32_t FACE = 1024;  // fp32 face bytes
    cbmm.reserve_back(2);
    cbcp.reserve_back(2);
    {
        volatile tt_l1_ptr uint32_t* za = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mm));
        volatile tt_l1_ptr uint32_t* zb = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cp));
        for (uint32_t i = 0; i < 2 * page / 4; ++i) {
            za[i] = 0;
            zb[i] = 0;
        }
    }
    for (uint32_t u = start; u < start + count; ++u) {
        const uint32_t r = u >> 1, off = (u & 1) * 2 * FACE;
        cbmm.reserve_back(1);
        cbcp.reserve_back(1);
#ifdef SK_ROW_MAX
        noc_async_read(s_m.get_noc_addr(r, off), get_write_ptr(cb_cp), FACE);
        noc_async_read_barrier();
        {
            // fp32 order on the bit patterns: negative values reversed (no FPU on this core)
            volatile tt_l1_ptr uint32_t* h = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cp));
            volatile tt_l1_ptr uint32_t* mx = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_mm));
            for (uint32_t t = 0; t < 16; ++t) {
                uint32_t best = h[t * 16], best_key = (best & 0x80000000u) ? ~best : (best | 0x80000000u);
                for (uint32_t c = 1; c < 16; ++c) {
                    const uint32_t b = h[t * 16 + c];
                    const uint32_t key = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
                    if (key > best_key) {
                        best_key = key;
                        best = b;
                    }
                }
                mx[t * 16] = best;
            }
        }
#else
        noc_async_read(s_mm.get_noc_addr(r, off), get_write_ptr(cb_mm), FACE);
        noc_async_read(s_m.get_noc_addr(r, off), get_write_ptr(cb_cp), FACE);
        noc_async_read_barrier();
#endif
        cbmm.push_back(1);
        cbcp.push_back(1);
    }
}
