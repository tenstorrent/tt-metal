// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DRAM Zero Fill RANGE kernel: writes zero pages to logical pages [page_base, page_base + num_pages) of a DRAM tensor.
// dram_zero_fill_kernel.cpp with a base page (DS41F-0178: zero ONE user's contiguous batches of a multi-user cache).
//
// NCRISC: Each core zeroes one L1 page, then writes it to its share of the range via noc_async_write_page +
//         TensorAccessor (logical page ids, so any interleaved or NdShardSpec layout).
// BRISC:  No-op.
// TRISC:  No-op.
//
// num_pages / pages_per_core are compile time; page_base is common runtime arg 1 (arg 0 = buffer address), so every
// range of one size on one tensor geometry reuses one cached program.

#include "../../../unified_kernels/kernel_op_api.hpp"
#include "../../../unified_kernels/kernel_utils.hpp"

void kernel_main() {
#if defined(COMPILE_FOR_NCRISC)
    constexpr uint32_t output_cb = get_named_compile_time_arg_val("output_cb");
    constexpr uint32_t num_pages = get_named_compile_time_arg_val("num_pages");
    constexpr uint32_t pages_per_core = get_named_compile_time_arg_val("pages_per_core");
    constexpr uint32_t page_size = get_named_compile_time_arg_val("page_size");
    constexpr uint32_t grid_start_x = get_named_compile_time_arg_val("grid_start_x");
    constexpr uint32_t grid_start_y = get_named_compile_time_arg_val("grid_start_y");
    constexpr uint32_t grid_end_x = get_named_compile_time_arg_val("grid_end_x");
    constexpr uint32_t grid_end_y = get_named_compile_time_arg_val("grid_end_y");

    uint32_t core_id = unified_kernels::linear_id_in_grid<true>(grid_start_x, grid_start_y, grid_end_x, grid_end_y);

    uint32_t buffer_addr = get_common_arg_val<uint32_t>(0);
    uint32_t page_base = get_common_arg_val<uint32_t>(1);
    constexpr auto ta_args = TensorAccessorArgs<0>();
    auto accessor = TensorAccessor(ta_args, buffer_addr);

    cb_reserve_back(output_cb, 1);
    uint32_t l1_addr = get_write_ptr(output_cb);

    // Zero the L1 scratch page
    volatile uint32_t* ptr = reinterpret_cast<volatile uint32_t*>(l1_addr);
    for (uint32_t i = 0; i < page_size / sizeof(uint32_t); i++) {
        ptr[i] = 0;
    }

    uint32_t start = core_id * pages_per_core;
    uint32_t end = start + pages_per_core;
    if (end > num_pages) {
        end = num_pages;
    }

    for (uint32_t i = start; i < end; i++) {
        noc_async_write_page(page_base + i, accessor, l1_addr);
    }
    noc_async_write_barrier();
#endif
}
