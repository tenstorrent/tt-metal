// SPDX-License-Identifier: Apache-2.0
#include "matrix.hpp"
#ifdef DSA_SPARE_ENTRY
#include "../../../gdp/connection/wide.hpp"
#include "../norm.hpp"
#endif

void kernel_main() {
#ifdef DSA_SPARE_ENTRY
    const uint32_t count = get_arg_val<uint32_t>(9);
    cb_wait_front(gamma_w, 3);
    cb_wait_front(scaler, 1);
    for (uint32_t i = 0; i < count; ++i) {
        mix();
    }
    cb_pop_front(gamma_w, 3);
    cb_pop_front(scaler, 1);
    using Norm = index_norm::LayerNorm<24, 3>;
    compute_kernel_hw_startup(Norm::x, Norm::one, Norm::mean);
    Norm::parameters();
    for (uint32_t i = 0; i < count; ++i) {
        Norm::row();
    }
#endif
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    side::project<96, 3, 12>();
#ifndef DSA_LOADER_DOWN
    side::project<32, 4, 8>();
#endif
}
