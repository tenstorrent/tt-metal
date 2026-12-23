// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The allocation policy: how a router's slots are shared among its channels, given only what each one needs.
//
// 0. Every channel starts at the protocol's minimum, and those with a higher floor are raised to it together.
// 1. Every channel gets enough, on whatever VC it is, before any gets more.
// 2. A channel that limits its whole VC gets its full rate, if what is left covers it. All or nothing: part of the way
//    is not known to help it, and the others can use the slots.
// 3. The rest is shared up to each channel's most: several flows at once run faster with more than the targets, and so
//    do packets smaller than the fabric's largest.
//
// Within steps 1 and 3 each slot goes to the channel with the least for its full rate, so channels fall short together.
// The order of the steps is a choice made here; the numbers are the needs'.
//
// The result depends only on the needs and their order, so every host sizes a router the same way.

#pragma once

#include <cstdint>
#include <vector>

#include "depth_needs.hpp"

namespace tt::tt_fabric::graph {

// Slots per channel, in the same order; the first wins a tie. `budget` must hold the minimum for each.
std::vector<uint32_t> share_slots(const std::vector<DepthNeeds>& needs, uint32_t budget);

}  // namespace tt::tt_fabric::graph
