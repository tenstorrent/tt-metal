// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hidden tap (DSV41_SPEC_TAPMEAN), writer (BRISC). Per column tile j of this core: row 0 of the T reduced tiles (cb_y) becomes row t of one
// zeroed fp32 tile (cb_g), as tap_concat's reader gathers the stock mean tiles (faces 0 / 1 hold rows 0..15, faces 2 / 3 rows 16..31); then
// the bf16 tiles of the compute go to column tile TAP * NT + j of the hidden [1,1,T,NTAP D] (rows >= T zero).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t cb_g = get_compile_time_arg_val(1);
    constexpr uint32_t cb_o = get_compile_time_arg_val(2);
    constexpr uint32_t T = get_compile_time_arg_val(3);
    constexpr uint32_t NT = get_compile_time_arg_val(4);
    constexpr uint32_t TAP = get_compile_time_arg_val(5);
    constexpr auto o_args = TensorAccessorArgs<6>();
    const uint32_t j0 = get_arg_val<uint32_t>(0);
    const uint32_t nt = get_arg_val<uint32_t>(1);
    Noc noc;
    const auto o_acc = TensorAccessor(o_args, get_common_arg_val<uint32_t>(0), 2048);
    experimental::CB cy(cb_y), cg(cb_g), co(cb_o);
    for (uint32_t k = 0; k < nt; ++k) {  // cb_g holds nt pages: the compute typecasts only after its reduce loop ends
        cg.reserve_back(1);
        volatile tt_l1_ptr uint32_t* d = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cg.get_write_ptr());
        for (uint32_t i = 0; i < 1024; ++i) {
            d[i] = 0;
        }
        for (uint32_t t = 0; t < T; ++t) {
            cy.wait_front(1);
            volatile tt_l1_ptr uint32_t* s = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cy.get_read_ptr());
            const uint32_t row = (((t >> 4) << 11) + ((t & 15) << 6)) >> 2;  // in words
            for (uint32_t i = 0; i < 16; ++i) {
                d[row + i] = s[i];
                d[row + 256 + i] = s[256 + i];
            }
            cy.pop_front(1);
        }
        cg.push_back(1);
    }
    for (uint32_t k = 0; k < nt; ++k) {
        co.wait_front(1);
        noc.async_write(co, o_acc, 2048, {.offset_bytes = 0}, {.page_id = TAP * NT + j0 + k, .offset_bytes = 0});
        noc.async_write_barrier();
        co.pop_front(1);
    }
}
