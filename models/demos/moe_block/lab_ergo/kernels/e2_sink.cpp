// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// LAB E2 sink: pops R x N0 pages of cb0 and R x N1 of cb1 (outputs stay in their L1-backed CBs; nothing moves)
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb0 = get_compile_time_arg_val(0);
    constexpr uint32_t n0 = get_compile_time_arg_val(1);
    constexpr uint32_t cb1 = get_compile_time_arg_val(2);
    constexpr uint32_t n1 = get_compile_time_arg_val(3);
    constexpr uint32_t R = get_compile_time_arg_val(4);
    constexpr uint32_t cb2 = get_compile_time_arg_val(5);
    constexpr uint32_t n2 = get_compile_time_arg_val(6);
    for (uint32_t r = 0; r < R; ++r) {
        if constexpr (n0) {
            cb_wait_front(cb0, n0);
            cb_pop_front(cb0, n0);
        }
        if constexpr (n1) {
            cb_wait_front(cb1, n1);
            cb_pop_front(cb1, n1);
        }
        if constexpr (n2) {
            cb_wait_front(cb2, n2);
            cb_pop_front(cb2, n2);
        }
    }
}
