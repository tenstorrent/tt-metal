// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_fabric {

// All offsets and credits are in data quanta. Both ends wrap *after* a packet if
// the next start could not accommodate a maximum packet. No tail record is sent.
struct PackedSenderRing {
    uint32_t capacity;
    uint32_t max_packet;

    constexpr uint32_t last_start() const { return capacity - max_packet; }
    constexpr bool closes_lap(uint32_t end) const { return end > last_start(); }

    // Only the producer needs the previous lap's unused suffix. Zero is the
    // initial value, including on a fresh connection with a zeroed cursor.
    struct Cursor {
        uint16_t offset;
        uint16_t gap;

        constexpr uint32_t encode() const { return offset | (static_cast<uint32_t>(gap) << 16); }
        static constexpr Cursor decode(uint32_t word) {
            return {static_cast<uint16_t>(word), static_cast<uint16_t>(word >> 16)};
        }
    };

    // If used <= offset, the previous lap has drained. Otherwise the unread
    // suffix of that lap starts at capacity - gap - (used - offset). Reaching
    // the wrap threshold passes every legal old packet start, so FIFO release
    // ensures that there can never be two old laps to track.
    constexpr uint32_t writable(Cursor cursor, uint32_t used) const {
        const uint32_t limit = used <= cursor.offset ? capacity : capacity - cursor.gap;
        return used < limit ? limit - used : 0;
    }

    // A cached window can extend through the tail into the next lap. Consume
    // the skipped suffix from that cache only; stream credits always count q.
    constexpr uint32_t advance(Cursor& cursor, uint32_t q) const {
        const uint32_t end = cursor.offset + q;
        if (closes_lap(end)) {
            cursor = {0, static_cast<uint16_t>(capacity - end)};
            return q + cursor.gap;
        }
        cursor.offset = static_cast<uint16_t>(end);
        return q;
    }
};

}  // namespace tt::tt_fabric
