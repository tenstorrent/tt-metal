// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <span>

namespace tt::tt_fabric {

class ControlPlane;

// Fills the 1D routing-path table (the paths of routing_l1_info_t's routing_path_table_1d, through the HAL's view): the
// route to each of the first `num_chips` chips of the line, at the stride the device reads (the fabric's
// LOW_LATENCY_NUM_WORDS words a route: hostdev/fabric_routing_path_interface.h).
void fill_1d_routing_path_table(std::span<std::uint8_t> paths, const ControlPlane& control_plane, uint16_t num_chips);

}  // namespace tt::tt_fabric
