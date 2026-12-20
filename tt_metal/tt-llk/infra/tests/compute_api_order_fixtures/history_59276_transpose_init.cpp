// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Historical: #59276.  transpose_init must configure llk_unpack_A_init with
// acc_to_dest=false to match transpose_tile's llk_unpack_A execute.  Fixed
// upstream; keep this regression fixture clean on both architectures.
#include "api/compute/common.h"
#include "api/compute/transpose.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    transpose_init(0);
    transpose_tile(0, 0, 0);
}
