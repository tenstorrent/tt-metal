// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Creating a custom kernel config buffer (experimental::CreateKernelConfigBuffer).
// Needs a device in slow dispatch; the fixture opens it with the HYBRID allocator.

#include <exception>
#include <string>

#include <gtest/gtest.h>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/experimental/kernel_config_buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/buffer.hpp>
#include <tt-metalium/experimental/per_core_allocation/mesh_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "tests/tt_metal/tt_metal/api/allocator/hybrid_allocator_fixture.hpp"

namespace tt::tt_metal {

using CustomKernelConfigBufferTest = HybridAllocatorTest;

namespace {

const CoreCoord kBlockedCore(0, 0);
const CoreCoord kFreeCore(1, 0);
const distributed::MeshCoordinate kDevice(0, 0);

// A blank kernel on both cores, on every device of the mesh.
distributed::MeshWorkload make_workload(distributed::MeshDevice& device) {
    Program program = CreateProgram();
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        CoreRange(kBlockedCore, kFreeCore),
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(device.shape()), std::move(program));
    return workload;
}

// A per-core L1 allocation on `core` alone, taking the slot the next allocation would get there.
std::shared_ptr<distributed::MeshBuffer> allocate_on(
    distributed::MeshDevice& device, const CoreCoord& core, bool bottom_up = false) {
    constexpr uint32_t kSize = 1024;
    BufferShardingArgs sharding_args(
        ShardSpecBuffer(CoreRangeSet(CoreRange(core)), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1}),
        TensorMemoryLayout::HEIGHT_SHARDED);
    experimental::per_core_allocation::set_per_core_allocation(sharding_args, true);
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = kSize},
        distributed::DeviceLocalBufferConfig{
            .page_size = kSize, .buffer_type = BufferType::L1, .sharding_args = sharding_args, .bottom_up = bottom_up},
        &device);
}

std::string error_of_create(
    distributed::MeshDevice& device,
    distributed::MeshWorkload& workload,
    const experimental::KernelConfigBufferAddresses& addresses) {
    try {
        experimental::CreateKernelConfigBuffer(device, workload, addresses);
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

}  // namespace

// The buffer has a shard on each of the workload's cores and is placed per core: a core whose first free slot is
// taken gets a different address from its neighbour.
TEST_F(CustomKernelConfigBufferTest, CreatesPerCoreBufferForWorkload) {
    auto& device = *this->devices_[0];
    auto blocker = allocate_on(device, kBlockedCore);

    auto workload = make_workload(device);
    auto buffer = experimental::CreateKernelConfigBuffer(device, workload);

    const auto blocked_region = buffer.region(kDevice, kBlockedCore);
    const auto free_region = buffer.region(kDevice, kFreeCore);
    EXPECT_GT(blocked_region.size, 0u);
    EXPECT_GT(free_region.size, 0u);
    EXPECT_NE(blocked_region.address, free_region.address);
}

// Each core's shard is sized for its own kernel group: kFreeCore also runs a second kernel, so its binaries, and its
// shard, are larger than kBlockedCore's.
TEST_F(CustomKernelConfigBufferTest, SizesEachCoreForItsKernelGroup) {
    auto& device = *this->devices_[0];

    Program program = CreateProgram();
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        CoreRange(kBlockedCore, kFreeCore),
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        kFreeCore,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(device.shape()), std::move(program));

    auto buffer = experimental::CreateKernelConfigBuffer(device, workload);

    EXPECT_LT(buffer.region(kDevice, kBlockedCore).size, buffer.region(kDevice, kFreeCore).size);
    EXPECT_EQ(buffer.max_size(), buffer.region(kDevice, kFreeCore).size);
}

// With addresses, each core's shard sits at its own address.
TEST_F(CustomKernelConfigBufferTest, PlacesEachShardAtItsAddress) {
    auto& device = *this->devices_[0];
    auto workload = make_workload(device);
    DeviceAddr base = 0;
    {
        auto probe = experimental::CreateKernelConfigBuffer(device, workload, /*bottom_up=*/true);
        base = probe.region(kDevice, kBlockedCore).address;
    }
    constexpr DeviceAddr kApart = 64 * 1024;

    auto buffer = experimental::CreateKernelConfigBuffer(
        device, workload, {{kDevice, {{kBlockedCore, base}, {kFreeCore, base + kApart}}}});

    EXPECT_EQ(buffer.region(kDevice, kBlockedCore).address, base);
    EXPECT_EQ(buffer.region(kDevice, kFreeCore).address, base + kApart);
}

// A shard whose range is taken is refused, naming the occupant, and the shards placed before it are freed.
TEST_F(CustomKernelConfigBufferTest, RefusesATakenRangeAndAllocatesNothing) {
    auto& device = *this->devices_[0];
    auto workload = make_workload(device);
    auto occupant = allocate_on(device, kFreeCore, /*bottom_up=*/true);
    const DeviceAddr taken = experimental::per_core_allocation::get_per_core_address(*occupant, kDevice, kFreeCore);
    const experimental::KernelConfigBufferAddresses addresses{{kDevice, {{kBlockedCore, taken}, {kFreeCore, taken}}}};

    const std::string error = error_of_create(device, workload, addresses);
    EXPECT_NE(
        error.find(fmt::format("per-core buffer {}", occupant->get_device_buffer(kDevice)->unique_id())),
        std::string::npos)
        << error;

    occupant.reset();
    auto buffer = experimental::CreateKernelConfigBuffer(device, workload, addresses);
    EXPECT_EQ(buffer.region(kDevice, kBlockedCore).address, taken);
}

TEST_F(CustomKernelConfigBufferTest, RefusesAddressesForADeviceThatRunsNoProgram) {
    auto& device = *this->devices_[0];
    auto workload = make_workload(device);
    const distributed::MeshCoordinate idle_device(device.shape()[0], 0);

    const std::string error =
        error_of_create(device, workload, {{kDevice, {{kBlockedCore, 0}, {kFreeCore, 0}}}, {idle_device, {}}});
    EXPECT_NE(error.find("which runs no program of the workload"), std::string::npos) << error;
}

TEST_F(CustomKernelConfigBufferTest, NeedsAnAddressForEveryCoreWithKernelsAndNoOther) {
    auto& device = *this->devices_[0];
    auto workload = make_workload(device);
    const CoreCoord idle_core(2, 0);

    EXPECT_NE(
        error_of_create(device, workload, {{kDevice, {{kBlockedCore, 0}}}}).find("No kernel config buffer address"),
        std::string::npos);
    EXPECT_NE(
        error_of_create(device, workload, {{kDevice, {{kBlockedCore, 0}, {kFreeCore, 0}, {idle_core, 0}}}})
            .find("which has no kernels"),
        std::string::npos);
}

}  // namespace tt::tt_metal
