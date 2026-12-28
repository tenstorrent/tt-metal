// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Negative: an unfolded wait bound leaves the credit unknown and reports nothing.
#include "api/compute/common.h"

void kernel_main() {
    cb_wait_front(0, get_arg_val(0));
    cb_pop_front(0, 1);
}
