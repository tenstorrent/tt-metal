// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_read.hpp"

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    if (core >= 84) {
        return;
    }
    for (uint32_t group = 0; group < GROUPS; ++group) {
#ifdef POST
#ifdef PARTIAL_ONLY
        column(2, get_arg_val<uint32_t>(3), core + group * 336, 84);
#else
        if (core < 32) {
            column(49, get_arg_val<uint32_t>(3), core + group * 128, 32);
        }
        if (!group) {
            column(3, get_arg_val<uint32_t>(2), core, 84, 32);
        }
#endif
        input(35, core, group);
#else
        input(49, core, group);
        if (!group) {
            column(1, get_arg_val<uint32_t>(3), core, 84, 1);
            if (core < WIDTH) {
                column(3, get_arg_val<uint32_t>(2), core, WIDTH, 84);
            }
        }
#endif
    }
}
