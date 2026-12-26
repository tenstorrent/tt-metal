// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The program's four core rectangles, each with binaries of its own (define ROLE): a core's logical coordinate, with
// what the role says about it told to the compiler, which then drops the other roles' code.  Small binaries matter
// beyond L1: the next program's kernels are sent to the cores while this program runs only if both fit the kernel
// config ring.

#pragma once

#include <cstdint>

namespace roles {

constexpr uint32_t RECT = 0, SHARED = 1, SCAN = 2, AGGREGATOR = 3;

struct Core {
    uint32_t x, y;
};

inline __attribute__((always_inline)) Core here() {
    const uint32_t x = get_absolute_logical_x(), y = get_absolute_logical_y();
    if constexpr (ROLE == RECT) {
        if (x >= 10 || y >= 8) {
            __builtin_unreachable();
        }
        return {x, y};
    } else if constexpr (ROLE == SHARED) {
        if (x > 5) {
            __builtin_unreachable();
        }
        return {x, 8};
    } else if constexpr (ROLE == SCAN) {
        if (x >= 8) {
            __builtin_unreachable();
        }
        return {x, 9};
    } else {
        return {10, 0};
    }
}

}  // namespace roles
