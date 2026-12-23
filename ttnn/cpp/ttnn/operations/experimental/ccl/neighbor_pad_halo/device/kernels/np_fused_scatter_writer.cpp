// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

// neighbor_pad_halo padded-output mode: copies this core's interior sticks into the padded output.
void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);    // interior source (input)
    const uint32_t dst_addr = get_common_arg_val<uint32_t>(1);  // padded output
    const uint32_t stick_start = get_arg_val<uint32_t>(0);
    const uint32_t stick_count = get_arg_val<uint32_t>(1);

    constexpr uint32_t page_size = get_compile_time_arg_val(0);
    constexpr uint32_t Hp = get_compile_time_arg_val(1);
    constexpr uint32_t Wp = get_compile_time_arg_val(2);
    constexpr uint32_t Hd = get_compile_time_arg_val(3);
    constexpr uint32_t Wd = get_compile_time_arg_val(4);
    constexpr uint32_t pH = get_compile_time_arg_val(5);
    constexpr uint32_t pW = get_compile_time_arg_val(6);
    constexpr uint32_t cb_id = get_compile_time_arg_val(7);
    constexpr uint32_t batch = get_compile_time_arg_val(8);

    constexpr auto x_args = TensorAccessorArgs<9>();
    constexpr auto dst_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const auto x_src = TensorAccessor(x_args, x_addr, page_size);
    const auto dst = TensorAccessor(dst_args, dst_addr, page_size);

    auto dst_page = [&](uint32_t gi) -> uint32_t {
        const uint32_t t = gi / (Hd * Wd);
        const uint32_t rem = gi - t * (Hd * Wd);
        const uint32_t h = rem / Wd;
        const uint32_t w = rem - h * Wd;
        return t * (Hp * Wp) + (h + pH) * Wp + (pW + w);
    };

    const uint32_t l1_base = get_write_ptr(cb_id);
    const uint32_t end = stick_start + stick_count;
    for (uint32_t gi = stick_start; gi < end; gi += batch) {
        const uint32_t n = (end - gi < batch) ? (end - gi) : batch;
        for (uint32_t k = 0; k < n; k++) {
            noc_async_read(get_noc_addr(gi + k, x_src), l1_base + k * page_size, page_size);
        }
        noc_async_read_barrier();
        for (uint32_t k = 0; k < n; k++) {
            noc_async_write(l1_base + k * page_size, get_noc_addr(dst_page(gi + k), dst), page_size);
        }
        noc_async_write_barrier();
    }
}
