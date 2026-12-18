// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "router_stage.hpp"

void kernel_main() {
    constexpr uint32_t cb_logit = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(2);
    constexpr uint32_t cb_key = get_compile_time_arg_val(3);
    constexpr uint32_t n_tiles = get_compile_time_arg_val(4);
    compute_kernel_hw_startup(cb_logit, cb_p);
    nemo_moe::router_scores<cb_logit, cb_bias, cb_p, cb_key>(n_tiles);
}
