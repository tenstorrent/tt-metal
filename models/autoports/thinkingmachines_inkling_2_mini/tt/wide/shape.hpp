// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
namespace ink::wide {
#ifdef INK_LOW_QKV
constexpr unsigned inputs = 144;
#else
constexpr unsigned inputs = 72;
#endif
struct Job {
    unsigned local = get_arg_val<uint32_t>(0);
    unsigned first = get_arg_val<uint32_t>(1);
    unsigned tiles = get_arg_val<uint32_t>(2);
    unsigned blocks = get_arg_val<uint32_t>(3);
    bool controlled = get_arg_val<uint32_t>(4);
    bool mlp = get_arg_val<uint32_t>(5);
    unsigned groups = get_arg_val<uint32_t>(6);
    unsigned stride = get_arg_val<uint32_t>(7);
    unsigned tasks() const { return tiles * groups; }
    unsigned branch(unsigned task) const { return mlp && controlled ? 3 : task % groups; }
    unsigned row(unsigned task) const { return 32 * (task / groups); }
    bool owns(unsigned task, unsigned col) const {
        if (col >= 70) {
            return false;
        }
        return groups == 1 || branch(task) == static_cast<unsigned>((col >= 52) + (col >= 61));
    }
};
}  // namespace ink::wide
