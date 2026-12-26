// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_read.hpp"

#if defined(PIPE_POST) || (PROMPT_DUAL & 2)
#include "prompt_write.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
#if !defined(PIPE_POST) && !(PROMPT_DUAL & 2)
    if (core >= 84) {
        return;
    }
#endif
#if PROMPT_DUAL & 2
    const uint32_t cb2 = get_write_ptr(2);
#endif
    for (uint32_t group = 0; group < GROUPS; ++group) {
#ifdef POST
#ifdef PARTIAL_ONLY
        column(2, get_arg_val<uint32_t>(3), core + group * 336, 84);
#else
        if (core < 32) {
            column(49, get_arg_val<uint32_t>(3), core + group * 128, 32);
        }
        if (core < 84 && !group) {
            column(3, get_arg_val<uint32_t>(2), core, 84, 32);
        }
#endif
        if (core < 84) {
            input(35, core, group);
        }
#ifdef PIPE_POST
        // Gather group g+1 while the writer exchanges group g. All
        // workers participate in the local delivery barriers.
        gather<49, 32>(core);
#endif
#else
        if (core < 84) {
            input(49, core, group);
            if (!group) {
                column(1, get_arg_val<uint32_t>(3), core, 84, 1);
                if (core < WIDTH) {
                    column(3, get_arg_val<uint32_t>(2), core, WIDTH, 84);
                }
            }
        }
#if PROMPT_DUAL & 2
        prompt_relay::gather<true>(core, group, cb2);
#endif
#endif
    }
}
