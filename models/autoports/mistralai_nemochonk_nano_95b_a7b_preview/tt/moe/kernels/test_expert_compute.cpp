// SPDX-License-Identifier: Apache-2.0
// Test compute: the expert stage (expert_stage.hpp).
#include <cstdint>
#include "expert_stage.hpp"

void kernel_main() {
    constexpr uint32_t cb_x = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_route = get_compile_time_arg_val(2);
    constexpr uint32_t cb_a = get_compile_time_arg_val(3);
    constexpr uint32_t cb_y = get_compile_time_arg_val(4);
    constexpr uint32_t ne = get_compile_time_arg_val(5);
    constexpr uint32_t U = get_compile_time_arg_val(6);
    ckernel::custom_mm_block_init<true, nemo_moe::MM_LAYOUT>(cb_x, cb_w, cb_a, 1);
    nemo_moe::expert_compute<cb_x, cb_w, cb_route, cb_a, cb_y, U>(ne);
}
