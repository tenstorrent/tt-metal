// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Binary unpack maps arg0 -> SrcA and arg1 -> SrcB.  Reconfiguring
// reconfig_data_format(in1, in0) therefore puts the formats on swapped sources.
#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/reconfig_data_format.h"

void kernel_main() {
    compute_kernel_hw_startup(0, 1, 16);
    reconfig_data_format(1, 0);
    add_init(0, 1);
    add_tiles(0, 1, 0, 0, 0);
}
