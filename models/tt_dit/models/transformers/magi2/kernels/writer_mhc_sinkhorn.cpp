// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 mHC Sinkhorn writer (half token-tiles): unit u's result sits in faces 0 / 1 of the CB page (rows 0-15);
// written to faces 2 * (u % 2) and 2 * (u % 2) + 1 of output page u / 2 (rows 16 * (u % 2) ... + 15).
// SK_COMPACT: also the same rows of the 4 compact coefficient tiles of h_res rows o = 0..3 (mhc_compact's layout:
// element (t, c) = h_res[t, 4 o + 2 (c / 16) + c % 2]) to pages (u / 2) 5 + o of hc.

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"
#include "work_split.hpp"

void kernel_main() {
    const uint32_t out_addr = get_common_arg_val<uint32_t>(0);
    const auto [start, count] = core_work();

    constexpr uint32_t cb_out = get_compile_time_arg_val(0);
    constexpr auto out_args = TensorAccessorArgs<1>();
    const uint32_t out_page = get_local_cb_interface(cb_out).fifo_page_size;
    const uint32_t half = out_page / 2;  // two faces
    const auto s_out = TensorAccessor(out_args, out_addr);

    CircularBuffer cbo(cb_out);
#ifdef SK_COMPACT
    constexpr auto hc_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr uint32_t cb_cmp = get_compile_time_arg_val(hc_args.next_compile_time_args_offset());
    const auto s_hc = TensorAccessor(hc_args, get_common_arg_val<uint32_t>(1));
    CircularBuffer cbcmp(cb_cmp);
    cbcmp.reserve_back(4);  // private scratch: the 4 compact half tiles
    const uint32_t cmp_base = get_write_ptr(cb_cmp);
#endif
    for (uint32_t u = start; u < start + count; ++u) {
        cbo.wait_front(1);
        noc_async_write(get_read_ptr(cb_out), s_out.get_noc_addr(u >> 1, (u & 1) * half), half);
#ifdef SK_COMPACT
        {
            volatile tt_l1_ptr uint32_t* src = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(cb_out));
            for (uint32_t o = 0; o < 4; ++o) {
                volatile tt_l1_ptr uint32_t* dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cmp_base + o * half);
                for (uint32_t t = 0; t < 16; ++t) {
                    // face 0 row t: h_res[t, 4 o .. 4 o + 3] as two aligned words
                    const uint32_t w0 = src[(t * 16 + 4 * o) >> 1], w1 = src[(t * 16 + 4 * o + 2) >> 1];
#pragma GCC unroll 8
                    for (uint32_t w = 0; w < 8; ++w) {
                        dst[t * 8 + w] = w0;
                        dst[128 + t * 8 + w] = w1;
                    }
                }
                noc_async_write(cmp_base + o * half, s_hc.get_noc_addr((u >> 1) * 5 + o, (u & 1) * half), half);
            }
        }
#endif
        noc_async_write_barrier();
        cbo.pop_front(1);
    }
}
