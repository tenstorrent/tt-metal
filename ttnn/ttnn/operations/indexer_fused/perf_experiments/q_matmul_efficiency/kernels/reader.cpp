// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Credits only: qr / wq_b are resident L1 shards backing the CBs, pushed one transport K-block at a time.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_qr = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wqb = get_compile_time_arg_val(1);
    constexpr uint32_t Rb = get_compile_time_arg_val(2);
    constexpr uint32_t C = get_compile_time_arg_val(3);
    constexpr uint32_t kb = get_compile_time_arg_val(4);
    constexpr uint32_t nkb = get_compile_time_arg_val(5);
    constexpr uint32_t iters = get_compile_time_arg_val(6);
    for (uint32_t it = 0; it < iters; ++it) {
        for (uint32_t b = 0; b < nkb; ++b) {
            cb_reserve_back(cb_qr, Rb * kb);
            cb_push_back(cb_qr, Rb * kb);
            cb_reserve_back(cb_wqb, kb * C);
            cb_push_back(cb_wqb, kb * C);
        }
    }
}
