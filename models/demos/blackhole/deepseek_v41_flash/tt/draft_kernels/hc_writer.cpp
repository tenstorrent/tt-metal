// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head collapse (DSV41_HEAD_COLLFUSE), writer (BRISC). Per column tile: row 0 of each of the T collapse tiles in cb_y becomes row t of
// one tile in cb_in (faces 0 / 1 hold rows 0..15, faces 2 / 3 rows 16..31; rows >= T zero), the stock reshape [T,1,1,D] -> [1,1,T,D]; then
// the x and x * x tiles of the compute go to DRAM.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in = get_compile_time_arg_val(1);
    constexpr uint32_t cb_x = get_compile_time_arg_val(2);
    constexpr uint32_t cb_xx = get_compile_time_arg_val(3);
    constexpr uint32_t T = get_compile_time_arg_val(4);
    constexpr auto x_args = TensorAccessorArgs<5>();
    constexpr auto xx_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto x_acc = TensorAccessor(x_args, get_common_arg_val<uint32_t>(0), 4096);
    const auto xx_acc = TensorAccessor(xx_args, get_common_arg_val<uint32_t>(1), 4096);
    experimental::CB cy(cb_y), cin(cb_in), cx(cb_x), cxx(cb_xx);
    for (uint32_t k = 0; k < nt; ++k) {
        cin.reserve_back(1);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cin.get_write_ptr());
        for (uint32_t i = 0; i < 1024; ++i) {
            d[i] = 0;
        }
        for (uint32_t t = 0; t < T; ++t) {
            cy.wait_front(1);
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cy.get_read_ptr());
            const uint32_t row = (((t >> 4) << 11) + ((t & 15) << 6)) >> 2;  // in words
            for (uint32_t i = 0; i < 16; ++i) {
                d[row + i] = s[i];               // face 0 / 2: columns 0..15
                d[row + 256 + i] = s[256 + i];   // face 1 / 3: columns 16..31
            }
            cy.pop_front(1);
        }
        cin.push_back(1);
        cx.wait_front(1);
        cxx.wait_front(1);
        noc.async_write(cx, x_acc, 4096, {.offset_bytes = 0}, {.page_id = j0 + k, .offset_bytes = 0});
        noc.async_write(cxx, xx_acc, 4096, {.offset_bytes = 0}, {.page_id = j0 + k, .offset_bytes = 0});
        noc.async_write_barrier();
        cx.pop_front(1);
        cxx.pop_front(1);
    }
}
