// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_write.hpp"
#if WIDE_PREFETCH & 1
#include "prompt_read.hpp"
#endif

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
#if WIDE_PREFETCH & 1
    // The writer cannot send anything until group's projection
    // retires. Use its idle NoC for the weights while the reader
    // gathers the first group's high/low activation columns.
    static_assert(PIPE_POST && (WIDE_RETURN == 3 || WIDE_RETURN == 4));
    if (core < 84) {
        column(3, get_arg_val<uint32_t>(2), core, 84, DENSE_PLANES * 32);
    }
#endif
    for (uint32_t group = 0; group < GROUPS; ++group) {
        write_prompt_group(core, group);
    }
}
