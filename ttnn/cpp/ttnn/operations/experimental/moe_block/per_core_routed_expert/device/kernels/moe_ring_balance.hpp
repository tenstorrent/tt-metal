// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Ring balancing of routed experts (moe_routing_index with ring_size > 1). Device q owns group q's experts and also
// holds the weights of group q - 1's. Per call, x[q] of group q's routed pairs move to device q + 1, chosen so that
// the busiest device's load T[s] - x[s] + x[s - 1] is smallest (0 <= x[q] <= T[q]); then the group's largest experts
// that fit in x[q] move there whole, so the same expert always computes the same rows. Integer and deterministic:
// every device computes the same plan from the same (all-gathered) routing.
namespace moe_ring {

// The moves for a busiest load of at most m, if there are any.
template <uint32_t R>
bool flow_feasible(const uint32_t* T, uint32_t m, uint32_t* x) {
    // x[s] = max(0, T[s] + x[s - 1] - m) around the ring, from a guess of the wrap-around x[R - 1] until it is stable
    uint32_t wrap = 0;
    for (uint32_t it = 0; it < 2 * R + 2; ++it) {
        uint32_t prev = wrap;
        for (uint32_t s = 0; s < R; ++s) {
            const uint32_t need = T[s] + prev;
            const uint32_t v = need > m ? need - m : 0;
            if (v > T[s]) {
                return false;
            }
            x[s] = v;
            prev = v;
        }
        if (x[R - 1] <= wrap) {
            return true;
        }
        wrap = x[R - 1];
    }
    return false;
}

// x[q]: pairs of group q to move to device q + 1 (all 0 if no bound below the largest load is feasible)
template <uint32_t R>
void flow(const uint32_t* T, uint32_t* x) {
    uint32_t sum = 0, largest = 0;
    for (uint32_t s = 0; s < R; ++s) {
        sum += T[s];
        largest = T[s] > largest ? T[s] : largest;
    }
    uint32_t lo = (sum + R - 1) / R, hi = largest;
    uint32_t tmp[R];
    while (lo < hi) {
        const uint32_t mid = (lo + hi) / 2;
        if (flow_feasible<R>(T, mid, tmp)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    if (!flow_feasible<R>(T, hi, x)) {
        for (uint32_t s = 0; s < R; ++s) {
            x[s] = 0;
        }
    }
}

}  // namespace moe_ring
