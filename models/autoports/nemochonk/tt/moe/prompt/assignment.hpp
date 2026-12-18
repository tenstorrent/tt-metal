// SPDX-License-Identifier: Apache-2.0
#pragma once

// Both RISCs and both projection stages must visit the same expert IDs.
// Within each period the primary lane takes one extra group. The next
// unvisited ID is also the completion watermark used by the sum workers.
namespace assignment {
constexpr uint32_t lanes = MOE_PAIRS ? 24 : 3;
constexpr uint32_t rounds = MOE_BALANCE;
constexpr uint32_t period = rounds * lanes + 1;
static_assert(!MOE_PAIRS || !rounds);

inline uint32_t size(uint32_t stream, uint32_t n) {
    if constexpr (!rounds) {
        return (n + lanes - 1 - stream) / lanes;
    }
    return (n / period) * (rounds + (stream == 0)) + (n % period + lanes - 1 - stream) / lanes;
}

inline uint32_t index(uint32_t stream, uint32_t group) {
    if constexpr (!rounds) {
        return lanes * group + stream;
    } else {
        const uint32_t step = rounds + (stream == 0);
        return (group / step) * period + (group % step) * lanes + stream;
    }
}
}  // namespace assignment
