// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: exp_tile_init overwrites vConstFloatPrgm2 parked by sfpu_bcast_scalar_load.
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/sfpu_binary_bcast.h"

void kernel_main() {
    sfpu_bcast_scalar_init();
    sfpu_bcast_scalar_load(0);
    exp_tile_init<false>();
    sfpu_mul_bcast_scalar(1);
}
