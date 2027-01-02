// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Regression: the analysis prelude must provide get_compile_time_arg_val even
// when the kernel includes only compute API headers, and discovery must supply
// enough synthetic compile-time arguments for high indices (e.g. index 10).
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"

void kernel_main() {
    constexpr uint32_t cb0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb1 = get_compile_time_arg_val(10);
    compute_kernel_hw_startup(cb0, cb1, 16);
    add_init(cb0, cb1);
    add_tiles(cb0, cb1, 0, 0, 0);
}
