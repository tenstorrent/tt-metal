// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Negative: constant-folded LLK_ASSERT condition is true.
#include "api/compute/common.h"
#include "llk_assert.h"

void kernel_main() {
    LLK_ASSERT(1 == 1, "true condition");
}
