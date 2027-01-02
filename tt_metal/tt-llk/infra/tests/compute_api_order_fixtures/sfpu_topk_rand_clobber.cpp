// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: topk_tile_init enables SFPU index tracking, clobbering rand_tile's control state.
#include "api/compute/common.h"
#include "api/compute/eltwise_unary/rand.h"
#include "api/compute/topk.h"

void kernel_main() {
    rand_tile_init(0);
    topk_tile_init();
    rand_tile(0, 0, 1);
}
