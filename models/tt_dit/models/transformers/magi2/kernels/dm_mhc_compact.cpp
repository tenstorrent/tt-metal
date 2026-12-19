// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC compact coefficient tiles (mhc_boundary.mhc_compact), one data-movement kernel: per row tile r, the
// N + 1 tiles of hc pages r (N + 1) + k: k < N from h_res row k (h_res columns N k ...), k = N from h_post (post columns
// POST_OFF ...); element (t, c) = coefficient 2 (c / 16) + c % 2 of row t (compute_mhc_boundary.cpp's post mix).

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

namespace {
// columns off .. off + 3 of the bf16 tile at src (off % 4 == 0, off + 3 < 16) as a compact tile at dst: per row two
// aligned words, each stored 8 times
FORCE_INLINE void compact_tile(uint32_t src_addr, uint32_t dst_addr, uint32_t off) {
    volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src_addr);
    volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst_addr);
    for (uint32_t t = 0; t < 32; ++t) {
        volatile tt_l1_ptr uint32_t* row = src + (((t >> 4) * 2 * 256 + (t & 15) * 16 + off) >> 1);
        const uint32_t w0 = row[0], w1 = row[1];
        volatile tt_l1_ptr uint32_t* d0 = dst + ((t >> 4) * 2) * 128 + (t & 15) * 8;
        volatile tt_l1_ptr uint32_t* d1 = d0 + 128;
#pragma GCC unroll 8
        for (uint32_t w = 0; w < 8; ++w) {
            d0[w] = w0;
            d1[w] = w1;
        }
    }
}
}  // namespace

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t N = get_compile_time_arg_val(1);
    constexpr uint32_t POST_OFF = get_compile_time_arg_val(2);
    constexpr auto res_args = TensorAccessorArgs<3>();
    constexpr auto post_args = TensorAccessorArgs<res_args.next_compile_time_args_offset()>();
    constexpr auto hc_args = TensorAccessorArgs<post_args.next_compile_time_args_offset()>();
    const auto s_res = TensorAccessor(res_args, get_common_arg_val<uint32_t>(0));
    const auto s_post = TensorAccessor(post_args, get_common_arg_val<uint32_t>(1));
    const auto s_hc = TensorAccessor(hc_args, get_common_arg_val<uint32_t>(2));
    const auto [start, count] = core_work();

    Noc noc;
    CircularBuffer c(cb);
    c.reserve_back(2 + N + 1);  // private scratch: the two raw tiles, the compact tiles
    const uint32_t page = get_local_cb_interface(cb).fifo_page_size;
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t r = start; r < start + count; ++r) {
        noc.async_read(s_res, c, page, {.page_id = r}, {.offset_bytes = 0});
        noc.async_read(s_post, c, page, {.page_id = r}, {.offset_bytes = page});
        noc.async_read_barrier();
        for (uint32_t k = 0; k <= N; ++k) {
            compact_tile(k < N ? base : base + page, base + (2 + k) * page, k < N ? N * k : POST_OFF);
            noc_async_write(base + (2 + k) * page, s_hc.get_noc_addr(r * (N + 1) + k), page);
        }
        noc_async_write_barrier();
    }
}
