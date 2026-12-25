// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

// Ethernet-core queries: a chip's Ethernet cores and their free L1, for host code that tests the NOC paths to and from
// them, e.g. the NOC integrity tests.
namespace tt::tt_metal::noc_integrity::ethernet {

struct EthernetCore {
    CoreCoord logical;       // logical Ethernet coordinate
    CoreCoord virtual_core;  // coordinate a NOC transaction addresses
    bool active = false;     // linked (active) core; false for an idle one
    int channel = -1;        // Ethernet channel
};

// Every Ethernet core (active and idle) of the chip at device_coord, sorted by channel.
std::vector<EthernetCore> get_ethernet_cores(
    const distributed::MeshDevice& mesh_device, const distributed::MeshCoordinate& device_coord);

// [start, end) of the unreserved L1 that both active and idle Ethernet cores of mesh_device leave to kernels.
struct EthernetL1Range {
    uint32_t start = 0;
    uint32_t end = 0;
};
EthernetL1Range get_common_unreserved_l1_range(const distributed::MeshDevice& mesh_device);

}  // namespace tt::tt_metal::noc_integrity::ethernet
