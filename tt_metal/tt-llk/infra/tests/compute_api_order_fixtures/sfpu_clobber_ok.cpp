// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Negative: each SFPU execute follows its own init without a shared-state clobber.
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    exp_tile_init<false>();
    exp_tile<false>(0);
    recip_tile_init<>();
    recip_tile<>(1);
    exp_tile_init<false>();
    exp_tile<false>(0);
}
