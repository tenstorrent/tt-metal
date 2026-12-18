// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape.hpp"

namespace ink::attn {

// Each user's logical page stripes must be identical for solo and batched decode.
// A physical worker evaluates one or more logical stripes without changing their order.
#ifdef INKLING_FIXED_SPLITS
constexpr unsigned partial_pages = 9;
inline unsigned physical_splits(unsigned batch) {
    return batch <= 1 ? 32 : batch <= 2 ? 16 : batch <= 4 ? 8 : batch <= 8 ? 4 : 2;
}
inline unsigned active_splits(unsigned pos, bool full) {
    if (pos == UINT32_MAX) {
        return 0;
    }
    unsigned first = full || pos < 1024 ? 0 : pos - 1023;
    unsigned count = 1 + pos / 128 - first / 128;
    return count < 32 ? count : 32;
}
#else
constexpr unsigned partial_pages = 1;
inline unsigned physical_splits(unsigned batch) { return 32 / batch; }
#endif

#ifdef INKLING_TEAM_REDUCE
#ifndef INKLING_FIXED_SPLITS
#error "User-parallel reduction requires fixed splits"
#endif
// A head publisher owns the final pair, including padding. Earlier pairs
// are assigned to SDPA workers from their respective 32-core KV group.
struct Reduction {
    unsigned head, first, stop;
    Reduction(unsigned worker, unsigned batch) {
        if (worker >= 64) {
            head = worker - 64;
            first = (batch - 1) / 2 * 2;
            stop = head < 6 ? batch : 0;
        } else {
            head = worker / 32 * 3 + worker % 4;
            first = worker % 32 / 4 * 2;
            stop = worker % 4 < 3 && first + 2 < batch ? first + 2 : 0;
        }
    }
};
#endif
// The local window spans at most nine pages. With a single user
// there is room for three workers per logical page in each group.
inline bool split_heads([[maybe_unused]] unsigned batch, [[maybe_unused]] bool full, [[maybe_unused]] unsigned pos) {
#if defined(INK_HEAD_WORKERS) || defined(INK_HEAD_SHORT)
#ifndef INKLING_FIXED_SPLITS
#error "Separate query head workers require fixed split order"
#endif
#ifdef INK_HEAD_SHORT
    // Keep three readers per KV only when no more than three pages
    // are visible. All context lengths past that use shared reads.
    return batch == 1 && pos < 3 * page_tokens;
#else
    return batch == 1 && !full;
#endif
#else
    return false;
#endif
}
struct Schedule {
    unsigned position;
    unsigned first;
    unsigned step;
    unsigned first_page;
    unsigned count;

    Schedule(unsigned pos, unsigned worker, unsigned batch, bool full) :
        position(pos),
        first(full || pos < 1024 ? 0 : pos - 1023),
        step(physical_splits(batch)),
        first_page(pos / 128),
        count(0) {
        unsigned split = worker % step;
        if (split_heads(batch, full, pos)) {
            split /= 3;
        }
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
#ifdef INKLING_FIXED_SPLITS
static_assert(16 * sizeof(PartialSet) <= partial_pages * 4096);
#endif

// Fixed reducers consume one user's gate at a time. Only the diagnostic
// comparing against the earlier variable-stripe algorithm needs a larger slot.
#if defined(INKLING_LOW_GATE) && !defined(INKLING_FIXED_SPLITS)
constexpr unsigned combination_pages = 8;
constexpr unsigned gate_slots = 16;
#else
constexpr unsigned combination_pages = 7;
constexpr unsigned gate_slots = 1;
#endif

struct alignas(32) Combination {
    Partial parts[32];  // laid out by user, then by split
    uint16_t gates[16][128];
#ifdef INKLING_LOW_GATE
    uint16_t low_gate[gate_slots][128];
#endif
    float sinks[16][16];
    uint32_t positions[16];
#if defined(INKLING_FAST_DECODE) && defined(INKLING_FIXED_SPLITS)
    float levels[32];
#endif
};
static_assert(sizeof(Combination) <= combination_pages * 4096);
}  // namespace ink::attn
