// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

// Each rank generates one quarter of the 32-row, per-branch jobs.
// Within a quarter, four groups of 24 stripes advance independently.
namespace ink::distributed {
struct Job {
    unsigned local = get_arg_val<uint32_t>(0);
    unsigned group = get_arg_val<uint32_t>(1);
    unsigned tiles = get_arg_val<uint32_t>(2);
    unsigned blocks = get_arg_val<uint32_t>(3);
    bool controlled = get_arg_val<uint32_t>(4);
    bool mlp = get_arg_val<uint32_t>(5);
    unsigned groups = get_arg_val<uint32_t>(6);
    unsigned rank = get_arg_val<uint32_t>(7);
    unsigned start = get_arg_val<uint32_t>(8);
    unsigned tasks() const { return tiles * groups; }
    unsigned slots() const { return (tasks() + 15) / 16; }
    unsigned first() const { return slots() * rank; }
    unsigned task(unsigned slot) const { return slot * 4 + group; }
    bool own(unsigned slot) const { return slot < first() + slots() && task(slot) < tasks(); }
    unsigned branch(unsigned slot) const { return mlp && controlled ? 3 : task(slot) % groups; }
    unsigned row(unsigned slot) const { return start + 32 * (task(slot) / groups); }
    bool projects(unsigned slot, unsigned col) const {
        return col < 70 && (groups == 1 || branch(slot) == static_cast<unsigned>((col >= 52) + (col >= 61)));
    }
};
}  // namespace ink::distributed
