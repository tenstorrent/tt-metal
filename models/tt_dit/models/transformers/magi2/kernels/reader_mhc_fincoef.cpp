// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// mhc_stats.mhc_fincoef, reader: the NC constant tiles of mhc_coef once (reader_mhc_coef.cpp), then
// per row tile r of this core the NQ chunks' U fp32 partial tiles of mhc_post_stats (reader_mhc_stats_fin.cpp).
// MHC_SK: also the Sinkhorn's column-sum and row-sum matrices once (common args 2, 3).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t part_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(0);
    constexpr uint32_t cb_c = get_compile_time_arg_val(1);
    constexpr uint32_t NQ = get_compile_time_arg_val(2);
    constexpr uint32_t U = get_compile_time_arg_val(3);
    constexpr uint32_t NC = get_compile_time_arg_val(4);
    constexpr auto p_args = TensorAccessorArgs<5>();
    constexpr auto c_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_p).fifo_page_size;
    const auto s_p = TensorAccessor(p_args, part_addr);
    const auto s_c = TensorAccessor(c_args, c_addr);
    Noc noc;
    CircularBuffer cbp(cb_p), cbc(cb_c);
    cbc.reserve_back(NC);
    for (uint32_t i = 0; i < NC; ++i) {
        noc.async_read(s_c, cbc, page, {.page_id = i}, {.offset_bytes = i * page});
    }
    noc.async_read_barrier();
    cbc.push_back(NC);
#ifdef MHC_SK
    {
        constexpr uint32_t cb_k = get_compile_time_arg_val(c_args.next_compile_time_args_offset());
        constexpr auto col_args = TensorAccessorArgs<c_args.next_compile_time_args_offset() + 1>();
        constexpr auto row_args = TensorAccessorArgs<col_args.next_compile_time_args_offset()>();
        const auto s_col = TensorAccessor(col_args, get_common_arg_val<uint32_t>(2));
        const auto s_row = TensorAccessor(row_args, get_common_arg_val<uint32_t>(3));
        CircularBuffer cbk(cb_k);
        cbk.reserve_back(2);
        noc.async_read(s_col, cbk, page, {.page_id = 0}, {.offset_bytes = 0});
        noc.async_read(s_row, cbk, page, {.page_id = 0}, {.offset_bytes = page});
        noc.async_read_barrier();
        cbk.push_back(2);
    }
#endif
    for (uint32_t r = start; r < start + count; ++r) {
        for (uint32_t q = 0; q < NQ; ++q) {
            cbp.reserve_back(U);
            for (uint32_t i = 0; i < U; ++i) {
                noc.async_read(s_p, cbp, page, {.page_id = (r * NQ + q) * U + i}, {.offset_bytes = i * page});
            }
            noc.async_read_barrier();
            cbp.push_back(U);
        }
    }
}
