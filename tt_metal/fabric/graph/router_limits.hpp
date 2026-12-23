// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// What a router can hold, from whoever owns each limit: the bounds every channel layout is made and checked within.

#pragma once

#include <cstdint>

#include <hostdevcommon/fabric_common.h>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/fabric_slot_allocator.hpp"

namespace tt::tt_fabric::graph {

// One slot fills while the other is sent
inline constexpr uint32_t kMinChannelSlots = slot_allocator::Limits{}.min_slots;
// The device's slot counters and the uint8 worker table
inline constexpr uint32_t kMaxChannelSlots = slot_allocator::Limits{}.max_slots;
static_assert(kMaxChannelSlots <= MAX_CHANNEL_BUFFER_SLOTS);

inline constexpr uint32_t kMaxVcs = builder_config::MAX_NUM_VCS;
inline constexpr uint32_t kMaxDownstreamPerVc = num_downstream_free_slots_names_per_vc;
// A sender's place among its router's senders goes to the device in this many bits
inline constexpr uint32_t kMaxSenderPositions = 1u << downstream_sender_position_bits;

inline constexpr uint32_t kSlotAlignment = 16;
inline constexpr uint32_t kRegionAlignment = 32;         // FabricEriscDatamoverConfig::buffer_alignment
inline constexpr uint32_t kMaxSlotAddressUnits = 65536;  // last slot address / 16 must be below it

}  // namespace tt::tt_fabric::graph
