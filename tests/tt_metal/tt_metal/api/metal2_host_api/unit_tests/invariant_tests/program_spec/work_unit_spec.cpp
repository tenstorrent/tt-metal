// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Local invariants of WorkUnitSpec (program_spec.hpp): non-empty kernels, target nodes on the device grid.

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <vector>

#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalDFB;
using test_helpers::MakeMinimalGen1DMKernel;
using test_helpers::MakeMinimalGen2DMKernel;
using test_helpers::MakeMinimalWorkUnit;
using test_helpers::ProgramSpecTestGen1;
using test_helpers::ProgramSpecTestQuasar;

TEST_F(ProgramSpecTestQuasar, CPU_WorkUnitSpecWithNoKernelsFails) {
    NodeCoord node{0, 0};

    ProgramSpec spec;
    spec.name = "test_program";

    auto kernel = MakeMinimalGen2DMKernel("kernel");
    spec.kernels = {kernel};

    WorkUnitSpec work_unit;
    work_unit.name = "work_unit";
    work_unit.target_nodes = node;
    work_unit.kernels = {};  // No kernels!
    spec.work_units = std::vector<WorkUnitSpec>{work_unit};

    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("Kernel 'kernel' is not referenced by any WorkUnitSpec")));
}

TEST_F(ProgramSpecTestQuasar, CPU_NodeRangeSetTargetNodesSucceeds) {
    // Test with NodeRangeSet (multiple disjoint ranges)
    NodeRangeSet nodes(std::set<NodeRange>{NodeRange{{0, 0}, {0, 1}}, NodeRange{{2, 0}, {2, 1}}});

    ProgramSpec spec;
    spec.name = "range_set_program";

    auto producer = MakeMinimalGen2DMKernel("producer");
    auto consumer = MakeMinimalGen2DMKernel("consumer");
    auto dfb = MakeMinimalDFB("dfb");

    producer.dfb_bindings.push_back(ProducerOf(DFBSpecName{"dfb"}, "out"));
    consumer.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"dfb"}, "in"));

    spec.kernels = {producer, consumer};
    spec.dataflow_buffers = {dfb};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", nodes, {"producer", "consumer"})};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

TEST_F(ProgramSpecTestQuasar, CPU_MultiNodeProgramSucceeds) {
    // A program spanning multiple nodes
    NodeRange nodes{{0, 0}, {1, 1}};  // 2x2 grid

    ProgramSpec spec;
    spec.name = "multi_node_program";

    auto producer = MakeMinimalGen2DMKernel("producer");
    auto consumer = MakeMinimalGen2DMKernel("consumer");
    auto dfb = MakeMinimalDFB("dfb");

    producer.dfb_bindings.push_back(ProducerOf(DFBSpecName{"dfb"}, "out"));
    consumer.dfb_bindings.push_back(ConsumerOf(DFBSpecName{"dfb"}, "in"));

    spec.kernels = {producer, consumer};
    spec.dataflow_buffers = {dfb};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", nodes, {"producer", "consumer"})};

    EXPECT_NO_THROW(Program(*mesh_device_, spec));
}

// WH N150 mock grid reference (wormhole_N150.yaml, harvest_mask=0x40 = 1 row harvested):
//   - Fast dispatch: compute_grid = 8x8 (y in [0,7]; one row reserved for dispatch)
//   - Slow dispatch: compute_grid = 8x9 (y in [0,8]; full logical tensix grid, no rows reserved)
//
// The apparent grid size is different in slow dispatch vs. fast dispatch mode. CI runs with
// both, so choose OOB coordinates that will fail in both cases.
//
// These tests use the WH mock device, not real hardware.

TEST_F(ProgramSpecTestGen1, CPU_KernelTargetsNodeBeyondGridYFails) {
    // y=9 is just outside the 9-row slow-dispatch grid (also outside the 8-row fast-dispatch grid).
    const NodeCoord oob_node{0, 9};

    ProgramSpec spec;
    spec.name = "test_program";

    auto kernel = MakeMinimalGen1DMKernel("dm_kernel");
    spec.kernels = {kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", oob_node, {"dm_kernel"})};

    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("out of bounds")));
}

TEST_F(ProgramSpecTestGen1, CPU_KernelTargetsOutOfBoundsNodeFails) {
    // x=8 is just outside the 8-column grid (same in fast and slow dispatch).
    const NodeCoord oob_node{8, 0};

    ProgramSpec spec;
    spec.name = "test_program";

    auto kernel = MakeMinimalGen1DMKernel("dm_kernel");
    spec.kernels = {kernel};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", oob_node, {"dm_kernel"})};

    EXPECT_THAT(
        [&] { Program(*mesh_device_, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::HasSubstr("out of bounds")));
}

// A mock opened with a dispatch config other than the default (ETH dispatch, as on an N300 board) is validated against
// the grid that config gives: the last row of its 8x8 compute grid is on the grid, as on the board, not out of the 8x7
// grid of the default config.
TEST(ProgramSpecTestMockN300, CPU_ValidationUsesTheDispatchConfigTheDeviceWasOpenedWith) {
    MetalEnv env(MetalEnvDescriptor{.mock_cluster_desc_path = get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 2)});
    auto mesh_device = distributed::MeshDevice::open_mesh_device(
        env,
        distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}),
        {.dispatch_core_config = DispatchCoreConfig(DispatchCoreType::ETH)});
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    if (std::getenv("TT_METAL_SLOW_DISPATCH_MODE") == nullptr) {
        // Slow dispatch reserves no dispatch cores, so there both configs give the full grid.
        EXPECT_EQ(grid, CoreCoord(8, 8));
    }
    const NodeCoord last_row{0, grid.y - 1};

    ProgramSpec spec;
    spec.name = "test_program";
    spec.kernels = {MakeMinimalGen1DMKernel("dm_kernel")};
    spec.work_units = std::vector<WorkUnitSpec>{MakeMinimalWorkUnit("work_unit", last_row, {"dm_kernel"})};

    EXPECT_NO_THROW(Program(*mesh_device, spec));
    mesh_device.reset();
}

}  // namespace
}  // namespace tt::tt_metal::experimental
