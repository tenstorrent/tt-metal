// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: cb_push_back consumes more tiles than cb_reserve_back credited on PACK.
#include "api/compute/common.h"

void kernel_main() {
    cb_reserve_back(1, 1);
    cb_push_back(1, 3);
}
