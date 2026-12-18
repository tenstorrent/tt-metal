// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "combine_stage.hpp"

void kernel_main() {
    constexpr uint32_t cb_part = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(1);
    constexpr uint32_t cb_chips = get_compile_time_arg_val(2);
    constexpr uint32_t cb_r = get_compile_time_arg_val(3);
    constexpr uint32_t cb_sq = get_compile_time_arg_val(4);
    constexpr uint32_t cb_s = get_compile_time_arg_val(5);
    constexpr uint32_t cb_scaler = get_compile_time_arg_val(6);
    constexpr uint32_t cb_g = get_compile_time_arg_val(7);
    constexpr uint32_t cb_rn = get_compile_time_arg_val(8);
    constexpr uint32_t n_parts = get_compile_time_arg_val(9);
    compute_kernel_hw_startup(cb_part, cb_part, cb_sum);
    nemo_moe::combine_local<cb_part, cb_sum>(n_parts);
    nemo_moe::combine_chips_norm<cb_chips, cb_r, cb_sq, cb_s, cb_scaler, cb_g, cb_rn>(4);
}
