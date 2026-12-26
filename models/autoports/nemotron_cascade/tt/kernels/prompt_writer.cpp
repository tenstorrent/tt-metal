// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "prompt_write.hpp"

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    for (uint32_t group = 0; group < GROUPS; ++group) {
        write_prompt_group(core, group);
    }
}
