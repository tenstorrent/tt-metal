// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: recip_tile_init overwrites the shared SFPU constants loaded by exp_tile_init.
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/eltwise_unary/recip.h"

void kernel_main() {
    exp_tile_init<false>();
    recip_tile_init<>();
    exp_tile<false>(0);
}
