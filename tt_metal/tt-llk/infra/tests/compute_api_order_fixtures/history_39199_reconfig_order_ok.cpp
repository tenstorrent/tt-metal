// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Historical positive pair for #39199 / docs/source/tt-metalium/tools/llk_asserts.rst:
// the same matmul with reconfig_data_format(in1, in0), matching matmul's
// SrcA=in1 / SrcB=in0 operand mapping.  Must be clean.
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    reconfig_data_format(1, 0);
    matmul_init(0, 1);
    matmul_tiles(0, 1, 0, 0, 0);
}
