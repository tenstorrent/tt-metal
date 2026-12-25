// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "debug_tools_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"

using namespace tt;
using namespace tt::tt_metal;

// AIHWE-8572: on Quasar-based chips a NOC register read wider than 8 B returns the first 8 B repeated, and a wider
// write drops the rest.
// Checks that the host watcher's NOC sanitizer allows a 4-byte register access and rejects 16-byte reads and writes.
TEST_F(MeshWatcherFixture, QuasarHostWatcherWideRegisterAccessAihwe8572) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar-only check";
    }
    const auto& mesh_device = this->devices_[0];
    const auto& cluster = MetalContext::instance().get_cluster();
    const ChipId device_id = mesh_device->get_device_ids()[0];
    const tt_cxy_pair target(device_id, mesh_device->worker_core_from_logical_core(CoreCoord{0, 0}));
    const uint64_t reg = MetalContext::instance().hal().get_noc_encoding_reg();

    uint32_t value = 0;
    EXPECT_NO_THROW(cluster.read_reg(&value, target, reg));

    std::vector<uint32_t> wide(4, 0);
    try {
        cluster.read_core(wide.data(), 16, target, reg);
        ADD_FAILURE() << "16-byte register read was not rejected";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("Host watcher"), std::string::npos) << e.what();
    }
    try {
        cluster.write_core(wide.data(), 16, target, reg);
        ADD_FAILURE() << "16-byte register write was not rejected";
    } catch (const std::exception& e) {
        EXPECT_NE(std::string(e.what()).find("Host watcher"), std::string::npos) << e.what();
    }
}
