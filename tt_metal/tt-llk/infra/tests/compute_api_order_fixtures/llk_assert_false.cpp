// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: constant-folded LLK_ASSERT condition is strictly false.
#include "api/compute/common.h"
#include "llk_assert.h"

void kernel_main() {
    LLK_ASSERT(1 == 2, "false condition");
}
