// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include <tt-umd/tt_device/tt_device.hpp>

namespace tt::tt_metal {

// A chip whose TTDevice has no firmware info provider (the Quasar simulator models no ARC) has no heartbeat to
// report, so the cluster answers 0 rather than dereferencing the missing provider.
TEST(ClusterArcTimerHeartbeat, ReportsZeroWithoutFirmwareInfo) {
    const Cluster& cluster = MetalContext::instance().get_cluster();
    bool checked_a_chip = false;
    for (const ChipId chip_id : cluster.mmio_chip_ids()) {
        auto* tt_device = cluster.get_driver()->get_chip(chip_id)->get_tt_device();
        if (tt_device == nullptr || tt_device->get_firmware_info_provider() != nullptr) {
            continue;
        }
        EXPECT_EQ(cluster.get_arc_timer_heartbeat(chip_id), 0u) << "chip " << chip_id;
        checked_a_chip = true;
    }
    if (!checked_a_chip) {
        GTEST_SKIP() << "Every chip has a firmware info provider";
    }
}

}  // namespace tt::tt_metal
