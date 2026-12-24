// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The order core 0 forwards the chips' runs of the row in, and the q cores add them in: this chip's own, then the
// others nearest first (chip + d, chip - d), so that a run is not held up by one that crosses more of the line.
template <uint32_t ring, bool wraps>
struct RunOrder {
    uint32_t chip[ring];

    explicit RunOrder(uint32_t me) {
        uint32_t n = 0;
        chip[n++] = me;
        for (uint32_t d = 1; n < ring; ++d) {
            const uint32_t after = me + d, before = me + ring - d;  // before: mod ring
            if (after < ring || wraps) {
                chip[n++] = after < ring ? after : after - ring;
            }
            if (n < ring && (d <= me || wraps)) {
                chip[n++] = before < ring ? before : before - ring;
            }
        }
    }
};
