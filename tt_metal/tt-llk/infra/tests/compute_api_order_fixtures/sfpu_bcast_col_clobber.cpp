// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: another SFPU init overwrites the parsed column-broadcast mask/replay state.
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/sfpu_binary_bcast.h"

void kernel_main() {
    sfpu_bcast_col_init();
    exp_tile_init<false>();
    sfpu_sub_bcast_col(0, 1);
}
