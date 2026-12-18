// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace tt::tt_fabric {

// An entry of the mux's shared transaction-ID ring (its header is fabric_msgs.h's FabricMuxV2SharedTridRingHeader)
using FabricMuxV2SharedTridRingEntry = uint32_t;

// Client runtime arg in place of the mux's base-address semaphore id when the mux's L1 map is at absolute
// addresses, rather than in program-local L1 (FabricMuxV2Config::place_in_program_local_l1).
constexpr uint32_t kFabricMuxV2NoL1BaseSemaphore = 0xFFFFFFFF;

}  // namespace tt::tt_fabric

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
// The mux's shared blocks (hostdev/fabric_msgs.h, the HAL codegen schema), by their fabric names. The host sizes them
// through the HAL's fabric_msgs factory instead.
#include "hostdev/fabric_msgs.h"

namespace tt::tt_fabric {
using ::FabricMuxV2SharedControlBlock;
using ::FabricMuxV2SharedTridRingHeader;
}  // namespace tt::tt_fabric
#endif
