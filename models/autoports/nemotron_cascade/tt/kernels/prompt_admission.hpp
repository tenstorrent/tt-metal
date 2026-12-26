// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace prompt_admission {
constexpr uint32_t packets = 21;
static_assert(TP_CHUNK >= 3 && TP_CHUNK <= 10);
constexpr uint32_t last = (packets - 1) / TP_CHUNK;
constexpr uint32_t bits = TP_CHUNK < 8 ? 4 : 5;
static_assert(2 * TP_CHUNK < (1u << bits) && bits * (last + 1) < 32);

// Both source workers for a packet increment the same digit. No
// lower-order arrivals can compensate for a missing earlier one.
inline constexpr uint32_t ticket(uint32_t packet) { return 1u << (bits * (last - packet / TP_CHUNK)); }

struct Window {
    uint32_t end = TP_CHUNK;
    uint32_t step = 2 * TP_CHUNK * ticket(0);
    uint32_t required = step;

    inline void advance() {
        const uint32_t available = packets - end;
        end += TP_CHUNK;
        step >>= bits;
        required += (end < packets) ? step : 2 * available;
    }
};
}  // namespace prompt_admission
