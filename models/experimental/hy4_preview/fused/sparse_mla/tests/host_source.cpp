// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host: kernels/sm_common.hpp source_list (the SOURCE form of a DFly2 draft row's selection), the kernels' own
// header. Reads lines "table_count src users top start chip cap" and prints "hist first own dropped" for each
// (fused/dfly2/tests/test_selection_host.py compares with the host model fused/dfly2/selection.py).

#include <cstdint>
#include <cstdio>

#define SM_SOURCE 1  // (the source form's part of the header)
#include "../kernels/sm_common.hpp"

int main() {
    unsigned count, src, users, top, start, chip, cap;
    while (std::scanf("%u %u %u %u %u %u %u", &count, &src, &users, &top, &start, &chip, &cap) == 7) {
        const sm::SourceList l = sm::source_list(count, src, users, top, start, chip, cap);
        std::printf("%u %u %u %u\n", l.hist, l.first, l.own, l.dropped);
    }
    return 0;
}
