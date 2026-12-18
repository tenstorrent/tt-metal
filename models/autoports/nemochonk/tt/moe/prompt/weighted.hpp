// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../../gdp/prefill/common.hpp"

namespace {
constexpr uint32_t products = 18, partial = 19;
void sum_projections() {
    cb_wait_front(products, 10);
    cb_reserve_back(partial, 1);
    compute_kernel_hw_startup(products, products, partial);
    tile_regs_acquire();
    for (uint32_t i = 0; i < 10; ++i) {
        copy_init(products);
        copy_tile(products, i, i != 0);
        uint32_t weight = 0;
        MATH(weight = ckernel::mailbox_read(ckernel::ThreadId::BriscThreadId));
        binop_with_scalar_tile_init();
        mul_unary_tile(i != 0, weight);
        if (i) {
            add_binary_tile_init();
            add_binary_tile(0, 1, 0);
        }
    }
    emit(partial, 1);
    cb_push_back(partial, 1);
    cb_pop_front(products, 10);
}

}  // namespace
