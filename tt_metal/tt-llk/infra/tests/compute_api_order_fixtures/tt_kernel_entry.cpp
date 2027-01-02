// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Entry-point coverage: the named-argument TT_KERNEL entry rather than
// kernel_main, tested on both architectures and all three TRISC threads.
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "experimental/kernel_args.h"

TT_KERNEL void compute() {
    compute_kernel_hw_startup(0, 1, 16);
    add_init(0, 1);
    add_tiles(0, 1, 0, 0, 0);
}
