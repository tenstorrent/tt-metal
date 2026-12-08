// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Trace capture on a mock device: a mock skips populate_dispatch_data, so its programs have no kernel binary bytes
// and no kernel binary buffer, and a captured workload must not use the prefetcher cache.

#include <cstdlib>

#include <gtest/gtest.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

namespace tt::tt_metal {
namespace {

TEST(MockTraceCaptureTest, CPU_CaptureOfAWorkloadWithNoKernelBytesDoesNotUseThePrefetcherCache) {
    // Only in a mock-mode process, as test_mock_cq_rings.cpp; trace capture needs fast dispatch.
    if (std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH") == nullptr ||
        std::getenv("TT_METAL_SLOW_DISPATCH_MODE") != nullptr) {
        GTEST_SKIP() << "Needs a mock-mode process (TT_METAL_MOCK_CLUSTER_DESC_PATH) with fast dispatch";
    }
    MetalEnv env(MetalEnvDescriptor{
        .mock_cluster_desc_path = experimental::get_mock_cluster_desc_name(tt::ARCH::WORMHOLE_B0, 1)});
    auto mesh_device = distributed::MeshDevice::open_mesh_device(
        env,
        distributed::MeshDeviceConfig(distributed::MeshShape{1, 1}),
        distributed::OpenMeshDeviceOptions{.trace_region_size = 64 * 1024});

    Program program = CreateProgram(*mesh_device);
    CreateKernel(
        program, "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp", CoreCoord{0, 0}, DataMovementConfig{});
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));

    auto& cq = mesh_device->mesh_command_queue();
    const auto trace_id = mesh_device->begin_mesh_trace(cq);
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    mesh_device->end_mesh_trace(cq, trace_id);
    mesh_device->replay_mesh_trace(cq, trace_id, /*blocking=*/false);
    distributed::Finish(cq);
    mesh_device->release_mesh_trace(trace_id);
    mesh_device.reset();
}

}  // namespace
}  // namespace tt::tt_metal
