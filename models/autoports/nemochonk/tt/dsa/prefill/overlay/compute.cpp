// SPDX-License-Identifier: Apache-2.0
#include "matrix.hpp"

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 2);
    side::project<96, 3, 12>();
#ifndef DSA_LOADER_DOWN
    side::project<32, 4, 8>();
#endif
}
