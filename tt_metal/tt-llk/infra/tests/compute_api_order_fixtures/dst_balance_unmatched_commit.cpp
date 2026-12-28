// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: tile_regs_commit without tile_regs_acquire on MATH.
#include "api/compute/common.h"

void kernel_main() {
    tile_regs_commit();
}
