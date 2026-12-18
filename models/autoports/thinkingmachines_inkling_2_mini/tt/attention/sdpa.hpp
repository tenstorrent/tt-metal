// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape.hpp"

namespace ink::attn {

struct Schedule {
    unsigned position;
    unsigned first;
    unsigned step;
    unsigned first_page;
    unsigned count;

    Schedule(unsigned pos, unsigned worker, unsigned batch, bool full) :
        position(pos), first(full || pos < 1024 ? 0 : pos - 1023), step(32 / batch), first_page(pos / 128), count(0) {
        unsigned split = worker % step;
        if (pos != UINT32_MAX && first_page >= first / 128 + split) {
            first_page -= split;
            count = 1 + (first_page - first / 128) / step;
        }
    }

    unsigned page(unsigned i) const { return first_page - i * step; }
    bool relative(unsigned i) const { return position - page(i) * 128 < 1151; }
};

struct alignas(32) Partial {
    float y[128];
    float maximum[16];
    float denominator[16];
};
struct alignas(32) PartialSet {
    Partial h[3];
    float rescale[3][16];
};
static_assert(sizeof(PartialSet) <= 4096);

struct alignas(32) Combination {
    Partial parts[32];  // laid out by user, then by split
    uint16_t gates[16][128];
    float sinks[16][16];
    uint32_t positions[16];
};
static_assert(sizeof(Combination) <= 7 * 4096);
}  // namespace ink::attn
