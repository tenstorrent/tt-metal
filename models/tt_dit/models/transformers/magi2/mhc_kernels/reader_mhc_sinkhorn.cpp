// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn: the column-sum and row-sum matrices (one fp32 tile each) once, then per token-tile r of this
// core the tile m[r] (exp of the logits) into both m CBs (one feeds the matmul, one the exact fp32 copy to dest).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t m_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t col_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t row_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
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

#if SK_LOGITS
    // a36 "hsk": m holds the logits h, common arg 3 the row maxima mx ([.., T, 1] fp32): h -> cb_cp, mx -> cb_mm
    const auto s_mx = TensorAccessor(m_args, get_common_arg_val<uint32_t>(3));
#endif
    for (uint32_t r = start; r < start + count; ++r) {
        cbmm.reserve_back(1);
        cbcp.reserve_back(1);
#if SK_LOGITS
        noc.async_read(s_mx, cbmm, page, {.page_id = r}, {.offset_bytes = 0});
#else
        noc.async_read(s_m, cbmm, page, {.page_id = r}, {.offset_bytes = 0});
#endif
        noc.async_read(s_m, cbcp, page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cbmm.push_back(1);
        cbcp.push_back(1);
    }
}
