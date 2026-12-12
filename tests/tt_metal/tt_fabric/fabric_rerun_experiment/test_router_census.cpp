// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <sstream>

#include "fabric_fixture.hpp"
#include "fabric/fabric_builder_context.hpp"
#include "fabric/fabric_context.hpp"
#include "tt_metal/hw/inc/hostdev/fabric_edm_packet_header.hpp"

namespace tt::tt_fabric::fabric_router_tests {

// Keep the addresses and participating channels with the gtest result. The census
// reads these words after this process exits, without opening a new Metal mesh.
TEST_F(Fabric2DFixture, RecordRouterCensusMap) {
    auto& ctx = tt_metal::MetalContext::instance();
    const auto& plane = ctx.get_control_plane();
    const auto& builder = plane.get_fabric_context().get_builder_context();
    const auto status_addr = builder.get_fabric_router_sync_address_and_status().first;
    const auto termination_addr = builder.get_fabric_router_termination_address_and_signal().first;
    RecordProperty("status_address", std::to_string(status_addr));
    RecordProperty("termination_address", std::to_string(termination_addr));
    RecordProperty("terminated", std::to_string(static_cast<uint32_t>(EDMStatus::TERMINATED)));

    std::ostringstream routers;
    for (const auto& device : get_devices()) {
        const auto chip = device->get_device_ids().at(0);
        const auto node = plane.get_fabric_node_id_from_physical_chip_id(chip);
        const auto& channels = plane.get_active_fabric_eth_channels(node);
        ASSERT_FALSE(channels.empty());
        const auto& soc = ctx.get_cluster().get_soc_desc(chip);
        for (const auto& [channel, direction] : channels) {
            const auto core = soc.get_eth_core_for_channel(channel, CoordSystem::TRANSLATED);
            routers << chip << ' ' << core.x << '-' << core.y << '\n';
        }
    }
    RecordProperty("routers", routers.str());
}

}  // namespace tt::tt_fabric::fabric_router_tests
