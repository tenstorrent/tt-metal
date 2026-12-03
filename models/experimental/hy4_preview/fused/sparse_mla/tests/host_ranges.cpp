// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Host: kernels/sm_common.hpp row_range (the RANGE form of a row's selection), the kernels' own header. Reads lines
// "top start chip cap" and prints "first n" for each (tests/test_ranges_host.py compares with the positions' stripe
// rows computed position by position).

#include <cstdint>
#include <cstdio>

#include "../kernels/sm_common.hpp"

int main() {
    unsigned top, start, chip, cap;
    while (std::scanf("%u %u %u %u", &top, &start, &chip, &cap) == 4) {
        const sm::Range r = sm::row_range(top, start, chip, cap);
        std::printf("%u %u\n", r.first, r.n);
    }
    return 0;
}
