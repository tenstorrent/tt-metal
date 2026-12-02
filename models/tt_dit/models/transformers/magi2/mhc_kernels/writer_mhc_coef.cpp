// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC coefficients (mhc_stats.mhc_coef): per row tile r, h (fp32) and hp (bf16) to page r.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t hp_addr = get_common_arg_val<uint32_t>(1);
    constexpr uint32_t cb_h = get_compile_time_arg_val(0);
    constexpr uint32_t cb_hp = get_compile_time_arg_val(1);
    constexpr auto h_args = TensorAccessorArgs<2>();
    constexpr auto hp_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t h_page = get_local_cb_interface(cb_h).fifo_page_size;
    const uint32_t hp_page = get_local_cb_interface(cb_hp).fifo_page_size;
    const auto s_h = TensorAccessor(h_args, h_addr);
    const auto s_hp = TensorAccessor(hp_args, hp_addr);
    Noc noc;
    CircularBuffer cbh(cb_h), cbhp(cb_hp);
    for (uint32_t r = start; r < start + count; ++r) {
        cbh.wait_front(1);
        noc.async_write(cbh, s_h, h_page, {.offset_bytes = 0}, {.page_id = r});
        cbhp.wait_front(1);
        noc.async_write(cbhp, s_hp, hp_page, {.offset_bytes = 0}, {.page_id = r});
        noc.async_write_barrier();
        cbh.pop_front(1);
        cbhp.pop_front(1);
    }
}
