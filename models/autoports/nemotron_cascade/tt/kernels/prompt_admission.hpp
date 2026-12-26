// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace prompt_admission {
#if TP_OWNER_STEP
constexpr uint32_t width = TP_OWNER_STEP;
#else
constexpr uint32_t width = TP_CHUNK;
#endif
constexpr uint32_t packets = 21;
static_assert(width >= 3 && width <= 10);
constexpr uint32_t last = (packets - 1) / width;
constexpr uint32_t bits = width < 8 ? 4 : 5;
static_assert(2 * width < (1u << bits) && bits * (last + 1) < 32);

// Both source workers for a packet increment the same digit. No
// lower-order arrivals can compensate for a missing earlier one.
inline constexpr uint32_t ticket(uint32_t packet) { return 1u << (bits * (last - packet / width)); }

struct Window {
    uint32_t end = width;
    uint32_t step = 2 * width * ticket(0);
    uint32_t required = step;

    inline void advance() {
        const uint32_t available = packets - end;
        end += width;
        step >>= bits;
        required += (end < packets) ? step : 2 * available;
    }
};
}  // namespace prompt_admission
