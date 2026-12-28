// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Negative: consumer wait/pop and producer reserve/push credits balance.
#include "api/compute/common.h"

void kernel_main() {
    cb_wait_front(0, 1 + 1);
    cb_pop_front(0, 2);
    cb_reserve_back(1, 3);
    cb_push_back(1, 1 + 2);
}
