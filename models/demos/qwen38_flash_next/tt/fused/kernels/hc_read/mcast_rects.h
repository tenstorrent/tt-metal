// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The merged hyper-connection read's multicasts (tt/fused/hc_read.py mcast_rects, QWEN38_HC_READ_V2): a set of
// destination cores as up to max_rects NoC rectangles, each exactly the destination cores it covers (the host checks
// that no other node lies inside one; tt/fused/hc_read.py mcast_rects). Runtime-arg block at `first`:
//   0 rectangle count n (<= max_rects), then max_rects x (x0, y0, x1, y1, dests): the NoC corners (x0 <= x1,
//   y0 <= y1) and the destinations a multicast from this core reaches there (the rectangle's cores, less this core
//   when it lies inside: a non-loopback multicast skips its sender). Rectangles past n are zero.

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"

namespace hc_mcast {

constexpr uint32_t RECT_FIELDS = 5;  // x0, y0, x1, y1, dests

struct Rect {
    uint32_t x0, y0, x1, y1, dests;
};

template <uint32_t max_rects>
FORCE_INLINE uint32_t rect_count(uint32_t first) {
    const uint32_t n = get_arg_val<uint32_t>(first);
    ASSERT(n <= max_rects);
    return n;
}

FORCE_INLINE Rect rect(uint32_t first, uint32_t r) {
    const uint32_t at = first + 1 + r * RECT_FIELDS;
    const Rect out{
        get_arg_val<uint32_t>(at),
        get_arg_val<uint32_t>(at + 1),
        get_arg_val<uint32_t>(at + 2),
        get_arg_val<uint32_t>(at + 3),
        get_arg_val<uint32_t>(at + 4)};
    // Bounds: a well-formed rectangle with at least one destination and no more than it covers.
    ASSERT(out.x0 <= out.x1 && out.y0 <= out.y1);
    ASSERT(out.dests >= 1 && out.dests <= (out.x1 - out.x0 + 1) * (out.y1 - out.y0 + 1));
    return out;
}

// The multicast address of L1 address `l1` on every core of r. NoC 1 runs the other way round the torus, so its
// multicast starts at the far corner (as the ttnn matmul multicasts swap start and end on NOC_1).
FORCE_INLINE uint64_t mcast_addr(const Rect& r, uint32_t l1) {
    if (noc_index == 0) {
        return get_noc_multicast_addr(r.x0, r.y0, r.x1, r.y1, l1);
    }
    return get_noc_multicast_addr(r.x1, r.y1, r.x0, r.y0, l1);
}

}  // namespace hc_mcast
