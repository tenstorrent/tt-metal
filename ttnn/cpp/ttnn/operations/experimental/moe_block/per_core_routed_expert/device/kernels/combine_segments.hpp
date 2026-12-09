// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// moe_routed_combine's order of work. Each batch's token tiles split into num_segments equal segments (1, or the
// ring size when a ring reduce-scatter consumes the batch: segment s is ring position s's rows), done in the order
// first, first - 1, first + 1, first - 2, first + 2, ... (mod num_segments). With first = my ring position +
// ring / 2 that is the order the ring reduce-scatter's steps read the slices: step i reads first -+ i. A batch is
// signalled in parts: after segments 0, 2, 4, ..., and the last (num_segments / 2 + 1 parts; one with 1 segment), part
// i holding exactly the slices of step i.
namespace moe_combine_segments {

inline uint32_t segment(uint32_t k, uint32_t first, uint32_t num_segments) {
    const uint32_t half = (k + 1) / 2;  // distance from first
    return (k % 2 == 1) ? (first + num_segments - half) % num_segments : (first + half) % num_segments;
}

inline bool signal_after(uint32_t k, uint32_t num_segments) { return k % 2 == 0 || k + 1 == num_segments; }

}  // namespace moe_combine_segments
