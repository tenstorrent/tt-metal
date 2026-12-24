// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "mhc_mix_pages.hpp"

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

// Every input is interleaved DRAM with FP32 tiles. Reuse its address mapping.
void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_y = get_compile_time_arg_val(1);
    constexpr uint32_t cb_raw = get_compile_time_arg_val(2);
    constexpr uint32_t n = get_compile_time_arg_val(3);
    constexpr uint32_t Ct = get_compile_time_arg_val(4);
    constexpr bool pre = get_compile_time_arg_val(5);
    constexpr auto args = TensorAccessorArgs<6>();
    const auto x = TensorAccessor(args, get_arg_val<uint32_t>(0));
    const auto coeff = TensorAccessor(args, get_arg_val<uint32_t>(1));
    const uint32_t start = get_arg_val<uint32_t>(2);
    const uint32_t count = get_arg_val<uint32_t>(3);
    const uint32_t page = get_local_cb_interface(cb_x).fifo_page_size;
    Noc noc;
    CircularBuffer cbx(cb_x), cby(cb_y), raw(cb_raw);
    for (uint32_t p = start; p < start + count; ++p) {
        const uint32_t r = p / Ct;
        const uint32_t c = p % Ct;
        if (p == start || c == 0) {
            constexpr uint32_t tiles = pre ? 1 : 2;
            raw.reserve_back(tiles);
            if constexpr (!pre) {
                const auto comb = TensorAccessor(args, get_arg_val<uint32_t>(5));
                noc.async_read(comb, raw, page, {.page_id = r}, {.offset_bytes = 0});
            }
            noc.async_read(coeff, raw, page, {.page_id = r}, {.offset_bytes = (tiles - 1) * page});
            noc.async_read_barrier();
            raw.push_back(tiles);
        }
        cbx.reserve_back(n);
        for (uint32_t i = 0; i < n; ++i) {
            noc.async_read(x, cbx, page, {.page_id = packed_stream_page(r, n, i, Ct, c)}, {.offset_bytes = i * page});
        }
        if constexpr (!pre) {
            const auto y = TensorAccessor(args, get_arg_val<uint32_t>(4));
            cby.reserve_back(1);
            noc.async_read(y, cby, page, {.page_id = p}, {.offset_bytes = 0});
        }
        noc.async_read_barrier();
        cbx.push_back(n);
        if constexpr (!pre) {
            cby.push_back(1);
        }
    }
    noc_async_full_barrier();
}
