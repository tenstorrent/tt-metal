// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC coefficients (mhc_stats.mhc_coef): the 5 constant fp32 tiles once (1/dim, eps, scale row, bias row,
// factor row), then per row tile of this core (the column-major deal of MHC_TOTAL) its ss and p tiles.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t ss_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t p_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_c = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr auto ss_args = TensorAccessorArgs<3>();
    constexpr auto p_args = TensorAccessorArgs<ss_args.next_compile_time_args_offset()>();
    constexpr auto c_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_in).fifo_page_size;
    const auto s_ss = TensorAccessor(ss_args, ss_addr);
    const auto s_p = TensorAccessor(p_args, p_addr);
    const auto s_c = TensorAccessor(c_args, c_addr);
    Noc noc;
    CircularBuffer cbin(cb_in), cbc(cb_c);
    cbc.reserve_back(NC);
    for (uint32_t i = 0; i < NC; ++i) {
        noc.async_read(s_c, cbc, page, {.page_id = i}, {.offset_bytes = i * page});
    }
    noc.async_read_barrier();
    cbc.push_back(NC);
    for (uint32_t r = start; r < start + count; ++r) {
        cbin.reserve_back(2);
        noc.async_read(s_ss, cbin, page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read(s_p, cbin, page, {.page_id = r}, {.offset_bytes = page});
        noc.async_read_barrier();
        cbin.push_back(2);
    }
}
