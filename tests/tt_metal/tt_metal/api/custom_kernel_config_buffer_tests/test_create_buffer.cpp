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
#include <tt-metalium/experimental/program_preparation.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/buffers/circular_buffer.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/program/program_impl.hpp"
#include "llrt/hal.hpp"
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

// The layout and the circular buffer ends the experimental queries report are the program's own.
TEST_F(CustomKernelConfigBufferTest, ReportsTheProgramsKernelConfigLayoutAndCircularBufferEnds) {
    auto& device = *this->devices_[0];
    const CoreRange cores(kBlockedCore, kFreeCore);
    constexpr uint32_t kCbSize = 2048;
    Program program = CreateProgram();
    const KernelHandle kernel = CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    SetRuntimeArgs(program, kernel, cores, {1, 2, 3});
    SetCommonRuntimeArgs(program, kernel, {4, 5});
    CreateSemaphore(program, cores, 0);
    CreateCircularBuffer(
        program, cores, CircularBufferConfig(kCbSize, {{0, tt::DataFormat::Float16_b}}).set_page_size(0, kCbSize / 2));
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(device.shape()), std::move(program));
    experimental::program_preparation::compile(device, workload);

    detail::ProgramImpl& program_impl = workload.get_programs().begin()->second.impl();
    const uint32_t tensix =
        MetalContext::instance().hal().get_programmable_core_type_index(HalProgrammableCoreType::TENSIX);
    const ProgramConfig& config = program_impl.get_program_config(tensix);
    const experimental::KernelConfigLayout layout = experimental::GetKernelConfigLayout(workload, kDevice);
    EXPECT_EQ(layout.size, program_impl.get_program_config_sizes()[tensix]);
    EXPECT_EQ(layout.rta_offset, config.rta_offset);
    EXPECT_EQ(layout.crta_offset, program_impl.get_kernel_groups(tensix).front()->crta_offsets.front());
    EXPECT_EQ(layout.sem_offset, config.sem_offset);
    EXPECT_EQ(layout.sem_size, config.sem_size);
    EXPECT_EQ(layout.cb_offset, config.cb_offset);
    EXPECT_EQ(layout.cb_size, config.cb_size);
    EXPECT_EQ(layout.dfb_offset, config.dfb_offset);
    EXPECT_EQ(layout.dfb_size, config.dfb_size);
    EXPECT_EQ(layout.kernel_text_offset, config.kernel_text_offset);
    EXPECT_EQ(layout.kernel_text_size, config.kernel_text_size);
    // Each part the program has takes room: three unique and two common runtime args, a semaphore, a CB.
    EXPECT_GE(layout.crta_offset - layout.rta_offset, 3 * sizeof(uint32_t));
    EXPECT_GE(layout.sem_offset - layout.crta_offset, 2 * sizeof(uint32_t));
    EXPECT_GT(layout.sem_size, 0u);
    EXPECT_GT(layout.cb_size, 0u);
    EXPECT_GT(layout.kernel_text_size, 0u);

    // Before launch places the CB, where it will place it; after, where it did. Done here as launch does it, since the
    // fixture's device may not run programs.
    const auto predicted = experimental::GetStaticCircularBufferEnds(device, workload, kDevice);
    program_impl.prepare_ephemeral_allocation(&device);
    program_impl.allocate_circular_buffers(&device);
    const auto placed = experimental::GetStaticCircularBufferEnds(device, workload, kDevice);
    EXPECT_EQ(predicted, placed);
    const auto& circular_buffer = program_impl.circular_buffers().front();
    ASSERT_EQ(placed.size(), 2u);
    for (const CoreCoord& core : {kBlockedCore, kFreeCore}) {
        EXPECT_EQ(placed.at(core), circular_buffer->address() + kCbSize);
    }
}

}  // namespace tt::tt_metal
