// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
void read_projection() {
    constexpr uint32_t role = get_compile_time_arg_val(0);
    constexpr uint32_t batch = get_compile_time_arg_val(2);
    constexpr uint32_t blocks = role == 0 ? 2 : 1;
    uint32_t bank = get_arg_val<uint32_t>(0), r = get_arg_val<uint32_t>(1);
    if (role == 24 && r >= 2) {
        return;
    }
    const auto base =
        get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(10)) + r * (role == 0 ? 264 : 96) * 2048;
    for (uint32_t pass = 0; pass < (role == 0 ? 3 : 1); ++pass) {
        uint32_t width = pass == 2 ? 72 : 96;
        for (uint32_t row = 0; row < batch; row += 32 * blocks) {
            for (uint32_t off = 0; off < width; off += 8) {
                auto src = base + (pass * 96 + off) * 2048;
                cb_reserve_back(26, 8);
                noc_async_read_one_packet(src, get_write_ptr(26), 8192);
                noc_async_read_one_packet(src + 8192, get_write_ptr(26) + 8192, 8192);
                noc_async_read_barrier();
                cb_push_back(26, 8);
            }
        }
    }
}
