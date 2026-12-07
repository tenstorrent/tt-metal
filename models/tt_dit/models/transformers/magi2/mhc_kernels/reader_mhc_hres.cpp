// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC h_res (mhc_stats.mhc_hres): once, the constant fp32 tiles (scale, bias row, reduce scaler 1.0, Sinkhorn
// column-sum and row-sum matrices); per row tile r of this core, h's fp32 tile r with columns 8..23 moved to 0..15 and
// zeros in 16..31 (as ttnn.slice + ttnn.pad of MHCSinkhorn's input; exact copies).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

namespace {
FORCE_INLINE uint32_t tile_el(uint32_t t, uint32_t c) {
    return ((t >> 4) * 2 + (c >> 4)) * 256 + (t & 15) * 16 + (c & 15);
}
}  // namespace

void kernel_main() {
    const uint32_t h_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t c_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t k_addr = get_common_arg_val<uint32_t>(2);
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_c = get_compile_time_arg_val(1);   // scale, bias (unpack-to-dest copies)
    constexpr uint32_t cb_one = get_compile_time_arg_val(2); // reduce scaler
    constexpr uint32_t cb_k = get_compile_time_arg_val(3);   // col_sum, row_sum
    constexpr uint32_t cb_raw = get_compile_time_arg_val(4);
    constexpr uint32_t OFF = get_compile_time_arg_val(5);    // first h_res column (8)
    constexpr uint32_t NN = get_compile_time_arg_val(6);     // 16
    constexpr auto h_args = TensorAccessorArgs<7>();
    constexpr auto c_args = TensorAccessorArgs<h_args.next_compile_time_args_offset()>();
    constexpr auto k_args = TensorAccessorArgs<c_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_absolute_logical_x() * MHC_GRID_Y + get_absolute_logical_y();
    constexpr uint32_t BASE = MHC_TOTAL / MHC_NCORES, REM = MHC_TOTAL % MHC_NCORES;
    const uint32_t count = BASE + (core_i < REM ? 1 : 0);
    const uint32_t start = core_i * BASE + (core_i < REM ? core_i : REM);

    const uint32_t page = get_local_cb_interface(cb_x).fifo_page_size;
    const auto s_h = TensorAccessor(h_args, h_addr);
    const auto s_c = TensorAccessor(c_args, c_addr);
    const auto s_k = TensorAccessor(k_args, k_addr);
    Noc noc;
    CircularBuffer cbx(cb_x), cbc(cb_c), cbone(cb_one), cbk(cb_k), cbraw(cb_raw);

    cbc.reserve_back(2);
    cbone.reserve_back(1);
    cbk.reserve_back(2);
    noc.async_read(s_c, cbc, page, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(s_c, cbc, page, {.page_id = 1}, {.offset_bytes = page});
    noc.async_read(s_c, cbone, page, {.page_id = 2}, {.offset_bytes = 0});
    noc.async_read(s_k, cbk, page, {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read(s_k, cbk, page, {.page_id = 1}, {.offset_bytes = page});
    noc.async_read_barrier();
    cbc.push_back(2);
    cbone.push_back(1);
    cbk.push_back(2);

    cbraw.reserve_back(1);  // private scratch
    volatile tt_l1_ptr uint32_t* raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_raw));
    for (uint32_t r = start; r < start + count; ++r) {
        noc.async_read(s_h, cbraw, page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read_barrier();
        cbx.reserve_back(1);
        volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_x));
        for (uint32_t t = 0; t < 32; ++t) {
            for (uint32_t c = 0; c < 32; ++c) {
                dst[tile_el(t, c)] = c < NN ? raw[tile_el(t, c + OFF)] : 0u;
            }
        }
        cbx.push_back(1);
    }
}
