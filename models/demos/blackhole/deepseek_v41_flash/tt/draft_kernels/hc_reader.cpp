// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head collapse (DSV41_HEAD_COLLFUSE), reader (NCRISC): the T pre tiles once, then per column tile j the T stream tiles (t, j) of the
// [T,1,4,D] fp32 streams (page t * NT + j), whole tiles with their padding rows as the stock matmul reads them. Row 0 of each pre tile gets
// the stock matmul in0 reader's last-K-tile padding (pad_last_ktile: columns >= KW set to 0.0), so tile padding of any value gives the stock
// result; rows >= 1 only reach output rows the writer drops (matmul rows are independent), so they are left as read.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_pre = get_compile_time_arg_val(0);
    constexpr uint32_t cb_st = get_compile_time_arg_val(1);
    constexpr uint32_t T = get_compile_time_arg_val(2);
    constexpr uint32_t NT = get_compile_time_arg_val(3);
    constexpr uint32_t KW = get_compile_time_arg_val(4);  // logical K of pre (4): its columns >= KW are zeroed
    constexpr auto pre_args = TensorAccessorArgs<5>();
    constexpr auto st_args = TensorAccessorArgs<pre_args.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto pre_acc = TensorAccessor(pre_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto st_acc = TensorAccessor(st_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB cpre(cb_pre), cst(cb_st);
    cpre.reserve_back(T);
    for (uint32_t t = 0; t < T; ++t) {
        noc.async_read(pre_acc, cpre, 4096, {.page_id = t, .offset_bytes = 0}, {.offset_bytes = t * 4096});
    }
    noc.async_read_barrier();
    if constexpr (KW > 0 && KW < 32) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cpre.get_write_ptr());
        for (uint32_t t = 0; t < T; ++t) {  // row 0: face 0 words 0..15 (columns 0..15), face 1 words 256..271 (columns 16..31)
            for (uint32_t c = KW; c < 32; ++c) {
                p[t * 1024 + (c >> 4) * 256 + (c & 15)] = 0;
            }
        }
        (void)p[(T - 1) * 1024 + 256 + 15];  // read back the last zeroed word: orders the stores before the push (as pad_tile.hpp drain_pad_stores)
    }
    cpre.push_back(T);
    for (uint32_t k = 0; k < nt; ++k) {
        const uint32_t j = j0 + k;
        cst.reserve_back(T);
        for (uint32_t t = 0; t < T; ++t) {
            noc.async_read(st_acc, cst, 4096, {.page_id = t * NT + j, .offset_bytes = 0}, {.offset_bytes = t * 4096});
        }
        noc.async_read_barrier();
        cst.push_back(T);
    }
}
