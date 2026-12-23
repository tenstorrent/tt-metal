// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <map>
#include <vector>

#include <fmt/format.h>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

namespace tt::tt_fabric::fabric_router_tests {

namespace {

using Table = tt::tt_fabric::tensix_fabric_connections_l1_info_t;
// Fabric init writes the read-only entries and the valid mask; read_write holds each worker's flow-control state,
// which worker kernels update at run time, so it is not compared
constexpr size_t kInitWrittenBytes = offsetof(Table, read_write);

// Every Tensix core's worker connection table on one chip, as the device holds it after fabric init
std::vector<Table> read_tables(ChipId chip) {
    auto& context = tt::tt_metal::MetalContext::instance();
    const auto& cluster = context.get_cluster();
    const auto address = context.hal().get_dev_addr(
        tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSIX_FABRIC_CONNECTIONS);
    std::vector<Table> out;
    for (const auto& core : cluster.get_soc_desc(chip).get_cores(CoreType::TENSIX, CoordSystem::TRANSLATED)) {
        Table table{};
        cluster.read_core(&table, sizeof(table), tt_cxy_pair(chip, core.x, core.y), address);
        out.push_back(table);
    }
    return out;
}

std::string hex(const Table& table) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&table);
    std::string out;
    out.reserve(2 * kInitWrittenBytes);
    for (size_t i = 0; i < kInitWrittenBytes; ++i) {
        out += fmt::format("{:02x}", bytes[i]);
    }
    return out;
}

// The written tables against every core's readback, on every chip of this host
void expect_written_tables_on_device(
    const std::map<ChipId, std::shared_ptr<tt::tt_metal::distributed::MeshDevice>>& devices) {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto written = control_plane.compute_worker_connection_tables();
    ASSERT_EQ(written.size(), devices.size());
    for (const auto& expected : written) {
        const auto tables = read_tables(expected.physical_chip_id);
        ASSERT_FALSE(tables.empty());
        size_t equal = 0;
        for (const auto& table : tables) {
            equal += std::memcmp(&table, &expected.worker, kInitWrittenBytes) == 0;
        }
        EXPECT_EQ(equal, tables.size()) << "chip " << expected.physical_chip_id << " (" << expected.node << ")";
        EXPECT_EQ(hex(tables[0]), hex(expected.worker)) << "chip " << expected.physical_chip_id;
    }
}

}  // namespace

// With the tensix extension off every Tensix core holds the same init-written table (entries and valid mask); its bytes
// are logged per chip so that two builds can be compared byte for byte
TEST_F(Fabric2DFixture, WorkerConnectionTableIsTheSameOnEveryTensixCore) {
    auto& context = tt::tt_metal::MetalContext::instance();
    const auto& control_plane = context.get_control_plane();
    ASSERT_EQ(control_plane.get_fabric_tensix_config(), tt::tt_fabric::FabricTensixConfig::DISABLED);
    ASSERT_FALSE(devices_map_.empty());
    for (const auto& [chip, device] : devices_map_) {
        const auto tables = read_tables(chip);
        ASSERT_FALSE(tables.empty());
        size_t same = 0;
        for (const auto& table : tables) {
            same += std::memcmp(&table, &tables[0], kInitWrittenBytes) == 0;
        }
        EXPECT_EQ(same, tables.size()) << "chip " << chip;
        EXPECT_NE(tables[0].valid_connections_mask, 0u) << "chip " << chip;
        log_info(
            tt::LogTest,
            "worker table chip {} cores {} same {} mask {:#x} bytes {}",
            chip,
            tables.size(),
            same,
            tables[0].valid_connections_mask,
            hex(tables[0]));
    }
}

// The table fabric init wrote is the one the control plane computes for its write, on every core of every chip of this
// host
TEST_F(Fabric2DFixture, WorkerConnectionTableIsTheComputedOne) { expect_written_tables_on_device(devices_map_); }
TEST_F(Fabric1DFixture, WorkerConnectionTableIsTheComputedOne) { expect_written_tables_on_device(devices_map_); }

}  // namespace tt::tt_fabric::fabric_router_tests
