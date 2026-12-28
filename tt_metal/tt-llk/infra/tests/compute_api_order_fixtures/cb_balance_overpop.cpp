// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Positive: cb_pop_front consumes more tiles than cb_wait_front credited on UNPACK.
#include "api/compute/common.h"

void kernel_main() {
    cb_wait_front(0, 1);
    cb_pop_front(0, 2);
}
