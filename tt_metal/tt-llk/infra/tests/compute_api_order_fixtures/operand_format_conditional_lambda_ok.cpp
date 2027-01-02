// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Regression for operand-format tracking through compile-time conditionals,
// helper wrappers, lambdas, and repeated matmul_tiles call sites.  Matmul maps
// in0 -> SrcB and in1 -> SrcA; each pair below configures the formats in that
// matching order, so the kernel must stay clean on both architectures.
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

template <bool reverse_pair>
void matmul_pair(uint32_t in0, uint32_t in1) {
    reconfig_data_format(reverse_pair ? in1 : in0, reverse_pair ? in0 : in1);
    matmul_init(in0, in1);
    auto unpack_and_math = [&](uint32_t a, uint32_t b) {
        matmul_tiles(a, b, 0, 0, 0);
    };
    unpack_and_math(in0, in1);
}

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    matmul_pair<true>(0, 1);
    reconfig_data_format(3, 2);
    matmul_init(2, 3);
    auto run = [&](uint32_t a, uint32_t b) { matmul_tiles(a, b, 0, 0, 0); };
    run(2, 3);
}
