// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// block_reduce compute: the pool phase alone (block_pool_compute.cpp).
//
// Named compile-time arg and compile-time args: the pool compute's.

#include "api/compute/compute_kernel_hw_startup.h"
#include "block_pool_compute.cpp"

void kernel_main() {
    using namespace block_pool::compute;
    compute_kernel_hw_startup(cb_x, cb_x, cb_out);
    block_pool::pool<0>();
}
