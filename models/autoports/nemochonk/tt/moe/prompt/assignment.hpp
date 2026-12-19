// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef NEMO_FOURTH_START
#include "fourth.hpp"
#endif

// Both RISCs and both projection stages must visit the same expert IDs.
// Within each period the primary lane takes one extra group. The next
// unvisited ID is also the completion watermark used by the sum workers.
namespace assignment {
// Modes 1/2 use a single producer per expert. 3..6 permit several
// groups in flight, with 1, 2, 4 or 8 DRAM banks per producer.
#if MOE_PAIRS >= 3
constexpr uint32_t banks = 1 << (MOE_PAIRS - 3);
#else
constexpr uint32_t banks = MOE_PAIRS ? 8 : 1;
#endif
constexpr uint32_t owners = 8 / banks;
constexpr uint32_t lanes = MOE_LANES * banks;
inline uint32_t source(uint32_t bank, uint32_t b) { return bank / banks * banks + (bank + b) % banks; }
#ifdef NEMO_LANE_BIAS
static_assert(MOE_BALANCE == 0 && lanes == 3 && NEMO_LANE_PLAN == 3);
constexpr uint32_t rounds = NEMO_LANE_BIAS;
#else
constexpr uint32_t rounds = MOE_BALANCE;
#endif
constexpr uint32_t period = rounds * lanes + 1;
static_assert(!MOE_PAIRS || !rounds);

#ifdef NEMO_FOURTH_START
static_assert(!rounds && lanes == 3 && !MOE_PAIRS);
using fourth::index;
using fourth::size;
#elif defined(NEMO_PREFER_LANE)
// The planner already wrote local counts and panel marks in every
// worker's list. Completion is measured in the same local units.
static_assert(!rounds && lanes == 3 && !MOE_PAIRS && NEMO_LANE_PLAN == 3);
inline uint32_t size(uint32_t, uint32_t n) { return n; }
inline uint32_t index(uint32_t, uint32_t group) { return group; }
#else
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
#endif
}  // namespace assignment
