// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Negative: an LLK_ASSERT condition that does not fold is not reported.
#include "api/compute/common.h"
#include "llk_assert.h"

void kernel_main() {
    uint32_t runtime_value = get_arg_val(0);
    LLK_ASSERT(runtime_value == 0, "runtime condition");
}
