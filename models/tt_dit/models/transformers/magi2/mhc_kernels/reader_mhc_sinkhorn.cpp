// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn: the column-sum and row-sum matrices (one fp32 tile each) once, then per token-tile r of this
// core the tile m[r] (exp of the logits) into both m CBs (one feeds the matmul, one the exact fp32 copy to dest).
// SK_LOGITS (a36 "hsk"): m holds the logits h and common arg 3 the row maxima mx ([.., T, 1] fp32): h -> cb_cp,
// mx -> cb_mm (the compute kernel makes exp(h - mx) itself).
// SK_HALF (a36 "skq"): unit u = token-tile u / 2, its rows 16 * (u % 2) ... + 15 (face 2 * (u % 2)) read into face 0
// of the CB page; the CB pages' other faces are zeroed once here and never written again.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t m_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t col_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t row_addr = get_common_arg_val<uint32_t>(2);
#ifndef MHC_CORE_OFF
#define MHC_CORE_OFF 0
#endif
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y() - MHC_CORE_OFF;
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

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

#if SK_LOGITS && SK_MXK
    // a42 "skmx": the row maxima are made by the compute kernel (into cb_mm): only h is read
    constexpr bool READ_MM = false;
    const auto& s_mm = s_m;
#elif SK_LOGITS
    constexpr bool READ_MM = true;
    const auto s_mm = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));
#else
    constexpr bool READ_MM = true;
    const auto& s_mm = s_m;
#endif

#if SK_HALF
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
#if PF_WAIT
        {  // a42 "pfuse": row r's logits come from the coefficient cores of this op (semaphore r - first row)
            volatile tt_l1_ptr uint32_t* sem =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(r - (start >> 1)));
            noc_semaphore_wait_min(sem, 1);
        }
#endif
        if constexpr (READ_MM) {
            cbmm.reserve_back(1);
            noc_async_read(s_mm.get_noc_addr(r, off), get_write_ptr(cb_mm), FACE);
        }
        cbcp.reserve_back(1);
        noc_async_read(s_m.get_noc_addr(r, off), get_write_ptr(cb_cp), FACE);
        noc_async_read_barrier();
        if constexpr (READ_MM) {
            cbmm.push_back(1);
        }
        cbcp.push_back(1);
    }
#else
    for (uint32_t r = start; r < start + count; ++r) {
#if PF_WAIT
        {
            volatile tt_l1_ptr uint32_t* sem =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(r - start));
            noc_semaphore_wait_min(sem, 1);
        }
#endif
        if constexpr (READ_MM) {
            cbmm.reserve_back(1);
            noc.async_read(s_mm, cbmm, page, {.page_id = r}, {.offset_bytes = 0});
        }
        cbcp.reserve_back(1);
        noc.async_read(s_m, cbcp, page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read_barrier();
        if constexpr (READ_MM) {
            cbmm.push_back(1);
        }
        cbcp.push_back(1);
    }
#endif
}
