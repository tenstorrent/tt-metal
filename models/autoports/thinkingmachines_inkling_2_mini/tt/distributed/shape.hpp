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
#ifdef INK_ROW_PRODUCER
    unsigned slots() const { return tiles / 4; }
#else
    unsigned slots() const { return (tasks() + 15) / 16; }
#endif
    unsigned first() const { return slots() * rank; }
#ifdef INK_ROW_PRODUCER
    unsigned task(unsigned slot) const { return slot * 3 + group; }
#else
    unsigned task(unsigned slot) const { return slot * 4 + group; }
#endif
    bool own(unsigned slot) const { return slot < first() + slots() && task(slot) < tasks(); }
    unsigned branch(unsigned slot) const { return mlp && controlled ? 3 : task(slot) % groups; }
    unsigned row(unsigned slot) const { return start + 32 * (task(slot) / groups); }
#ifdef INK_ROW_OWNER
    // Divide a column-major traversal equally across the 96 workers.
    // Each interval spans at most two adjacent weight columns.
    unsigned worker() const { return group * 24 + local; }
    unsigned cut(unsigned i) const { return tiles * 70 * i / 96; }
    unsigned begin() const { return cut(worker()); }
    unsigned end() const { return cut(worker() + 1); }
    unsigned column(unsigned i) const { return i / tiles; }
    unsigned tile(unsigned i) const { return i % tiles; }
    unsigned source(unsigned i) const {
        unsigned col = column(i);
        return groups * tile(i) + (groups == 1 ? 0 : (col >= 52) + (col >= 61));
    }
#endif
    bool projects(unsigned slot, unsigned col) const {
        return col < 70 && (groups == 1 || branch(slot) == static_cast<unsigned>((col >= 52) + (col >= 61)));
    }
};
}  // namespace ink::distributed
