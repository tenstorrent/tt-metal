// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mesh_device_ownership.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_config.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>

namespace tt::tt_metal {

// A single-process job drives every chip, so it owns every coordinate.
TEST(MeshDeviceOwnership, CPU_SingleProcessOwnsEveryCoordinate) {
    MetalEnv env({.mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
    auto mesh =
        distributed::MeshDevice::open_mesh_device(env, distributed::MeshDeviceConfig{distributed::MeshShape{1u, 2u}});
    const auto this_rank = distributed::multihost::DistributedContext::get_current_world()->rank();

    for (const auto& coord : distributed::MeshCoordinateRange(mesh->shape())) {
        EXPECT_EQ(experimental::get_owner_rank(*mesh, coord), this_rank) << coord;
    }
}

}  // namespace tt::tt_metal
