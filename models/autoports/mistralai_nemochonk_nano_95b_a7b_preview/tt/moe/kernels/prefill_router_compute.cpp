// SPDX-License-Identifier: Apache-2.0
// Prefill router compute: p = sigmoid(logit), key = p + bias, fp32 (unpack-to-dest fp32 on cb_logit and cb_bias).
#include <cstdint>
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/sigmoid.h"
#include "api/compute/pack.h"

void kernel_main() {
    constexpr uint32_t cb_logit = get_compile_time_arg_val(0);
    constexpr uint32_t cb_bias = get_compile_time_arg_val(1);
    constexpr uint32_t cb_p = get_compile_time_arg_val(2);
    constexpr uint32_t cb_key = get_compile_time_arg_val(3);
    constexpr uint32_t NT = 16;
    const uint32_t n_tr = get_arg_val<uint32_t>(0);
    if (n_tr == 0) {
        return;
    }
    compute_kernel_hw_startup(cb_logit, cb_p);
    cb_wait_front(cb_bias, NT);
    for (uint32_t i = 0; i < n_tr; ++i) {
        cb_wait_front(cb_logit, NT);
        cb_reserve_back(cb_p, NT);
        cb_reserve_back(cb_key, NT);
        for (uint32_t t = 0; t < NT; ++t) {
            tile_regs_acquire();
            copy_init(cb_logit);
            copy_tile(cb_logit, t, 0);
            sigmoid_tile_init<false>();
            sigmoid_tile<VectorMode::RC, false>(0);
            copy_init(cb_bias);
            copy_tile(cb_bias, t, 1);
            add_binary_tile_init();
            add_binary_tile(0, 1, 1);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(0, cb_p, t);
            pack_tile<true>(1, cb_key, t);
            tile_regs_release();
        }
        cb_push_back(cb_p, NT);
        cb_push_back(cb_key, NT);
        cb_pop_front(cb_logit, NT);
    }
    cb_pop_front(cb_bias, NT);
}
