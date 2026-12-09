// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host-side bounds that compute_fabric_connection_rt_args puts on semaphore L1 addresses.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>

#include <internal/fabric.hpp>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using tt::tt_metal::HalL1MemAddrType;
using tt::tt_metal::HalMemType;
using tt::tt_metal::HalProgrammableCoreType;
using tt::tt_metal::distributed::MeshCoordinate;
using tt::tt_metal::distributed::MeshDevice;

// The EDM lands 16 B at each semaphore address.
constexpr uint32_t kSemaphoreBytes = 16;

class Fabric1DExpandedWorkerL1Fixture : public BaseFabricFixture {
protected:
    // One allocator alignment step above the default worker_l1_size puts the L1 allocator base below
    // DEFAULT_UNRESERVED.
    static void SetUpTestSuite() {
        const auto& hal = tt::tt_metal::MetalContext::instance().hal();
        const size_t worker_l1_size =
            hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED) +
            std::max(hal.get_alignment(HalMemType::DRAM), hal.get_alignment(HalMemType::L1));
        BaseFabricFixture::DoSetUpTestSuite(
            FabricConfig::FABRIC_1D,
            std::nullopt,
            FabricTensixConfig::DISABLED,
            FabricUDMMode::DISABLED,
            worker_l1_size);
    }
    static void TearDownTestSuite() { BaseFabricFixture::DoTearDownTestSuite(); }
};

struct NeighbourConnection {
    std::shared_ptr<MeshDevice> device;
    FabricNodeId src;
    FabricNodeId dst;
};

// A connection from the first chip the fixture opened that has a neighbour on its mesh, if any.
std::optional<NeighbourConnection> FindNeighbourConnection(BaseFabricFixture* fixture) {
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    for (const auto& device : fixture->get_devices()) {
        const FabricNodeId src = device->get_fabric_node_id(MeshCoordinate(0, 0));
        for (const auto direction :
             {RoutingDirection::E, RoutingDirection::W, RoutingDirection::N, RoutingDirection::S}) {
            const auto neighbours = control_plane.get_intra_chip_neighbors(src, direction);
            if (!neighbours.empty()) {
                return NeighbourConnection{device, src, FabricNodeId(src.mesh_id, neighbours.front())};
            }
        }
    }
    return std::nullopt;
}

void ComputeWithSemaphoresAt(const NeighbourConnection& connection, uint32_t address) {
    tt::tt_metal::internal::compute_fabric_connection_rt_args(
        *connection.device, connection.src, {connection.dst}, {}, {address}, {address}, true);
}

uint32_t L1AllocatorBase(const NeighbourConnection& connection) {
    return connection.device->allocator()->get_base_allocator_addr(HalMemType::L1);
}

}  // namespace

TEST_F(Fabric1DFixture, FabricSemaphoreL1AddressesMustLieInAllocatableL1) {
    const std::optional<NeighbourConnection> connection = FindNeighbourConnection(this);
    if (!connection.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const uint32_t l1_end = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE) +
                            hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    const uint32_t base = L1AllocatorBase(*connection);

    EXPECT_NO_THROW(ComputeWithSemaphoresAt(*connection, base));
    EXPECT_NO_THROW(ComputeWithSemaphoresAt(*connection, l1_end - kSemaphoreBytes));
    EXPECT_THAT(
        [&] { ComputeWithSemaphoresAt(*connection, base - kSemaphoreBytes); },
        ThrowsMessage<std::runtime_error>(HasSubstr("below allocatable L1")));
    EXPECT_THAT(
        [&] { ComputeWithSemaphoresAt(*connection, l1_end); },
        ThrowsMessage<std::runtime_error>(HasSubstr("landing zone")));
    EXPECT_THAT(
        [&] { ComputeWithSemaphoresAt(*connection, l1_end - kSemaphoreBytes + 1); },
        ThrowsMessage<std::runtime_error>(HasSubstr("aligned")));
}

TEST_F(Fabric1DExpandedWorkerL1Fixture, FabricSemaphoreL1AddressesFollowTheL1AllocatorBase) {
    const std::optional<NeighbourConnection> connection = FindNeighbourConnection(this);
    if (!connection.has_value()) {
        GTEST_SKIP() << "No pair of neighbouring chips found";
    }
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const uint32_t base = L1AllocatorBase(*connection);
    ASSERT_LT(base, hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED));

    EXPECT_NO_THROW(ComputeWithSemaphoresAt(*connection, base));
    EXPECT_THAT(
        [&] { ComputeWithSemaphoresAt(*connection, base - kSemaphoreBytes); },
        ThrowsMessage<std::runtime_error>(HasSubstr("below allocatable L1")));
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    EXPECT_THAT(
        [&] {
            tt::tt_metal::internal::compute_fabric_connection_rt_args(
                connection->src, {connection->dst}, {}, {base}, {base}, true);
        },
        ThrowsMessage<std::runtime_error>(HasSubstr("below allocatable L1")));
#pragma GCC diagnostic pop
}

}  // namespace tt::tt_fabric::fabric_router_tests
