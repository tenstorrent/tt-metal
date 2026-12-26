// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Historical negative pair for #39199 / docs/source/tt-metalium/tools/llk_asserts.rst:
// matmul maps in0 -> SrcB and in1 -> SrcA, so reconfig_data_format(in0, in1)
// puts the formats on the wrong source and trips the unpacker verification
// LLK_ASSERT.  The operand format check must flag this pair.
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    reconfig_data_format(0, 1);
    matmul_init(0, 1);
    matmul_tiles(0, 1, 0, 0, 0);
}
