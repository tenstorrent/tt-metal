// SPDX-License-Identifier: Apache-2.0
#pragma once

// First cached K slice in CB52, next three in CB18. Uncached slices
// alternate between two slots in CB2, in increasing K order.
inline uint32_t cache_position(uint32_t block, [[maybe_unused]] uint32_t first) {
#ifdef NEMO_ALTERNATE_X
    return block % 2 == first ? block / 2 : 4;
#else
    return block;
#endif
}

inline uint32_t activation_slot(uint32_t position) { return position == 0 ? 52 : position < 4 ? 18 : 2; }

#ifdef NEMO_PAIR_X
constexpr uint32_t columns_per_slice = 2;
#else
constexpr uint32_t columns_per_slice = 1;
#endif
