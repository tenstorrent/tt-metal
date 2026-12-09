// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/memory/cross_program/global_semaphore.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <thread>
#include <variant>
#include <vector>

#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include "command_queue_fixture.hpp"
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "dispatch_test_utils.hpp"
#include <gmock/gmock.h>
#include "gtest/gtest.h"
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/observability/profiler/device_profiler.hpp>
#include "hostdevcommon/kernel_structs.h"
#include "llrt.hpp"
#include "multi_command_queue_fixture.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/runtime_args_data.hpp>
#include <tt_stl/span.hpp>
#include <tt_stl/strong_type.hpp>
#include "sub_device_test_utils.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "unit_tests_dispatch_utils.hpp"
#include <tt-metalium/workload/specification/program_spec.hpp>

// Access to internal API: ProgramImpl::validate_circular_buffer_region, legacy dataflow buffers
#include "tt_metal/impl/dataflow_buffer/dataflow_buffer.hpp"
#include "tt_metal/impl/program/program_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

constexpr uint32_t k_local_l1_size = 3200;
const std::string k_coordinates_kernel_path = "tests/tt_metal/tt_metal/test_kernels/misc/read_my_coordinates_2_0.cpp";
const std::string k_syncer_kernel_path = "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/syncer.cpp";

static tt_metal::Program create_blank_program(distributed::MeshDevice& mesh_device, const CoreRangeSet& cores) {
    return make_single_kernel_program(
        mesh_device,
        "blank",
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        cores,
        {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0});
}

// Compile-time varargs lead a spec-built kernel's compile-time args, so get_compile_time_arg_val(0) reads the address.
static KernelSpec make_counter_kernel_spec(uint32_t counter_address, DataMovementProcessor processor) {
    return KernelSpec{
        .unique_id = KernelSpecName{"local_counter_increment"},
        .source = "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/local_counter_increment.cpp",
        .num_threads = 1,
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = processor, .noc = static_cast<NOC>(processor)},
            },
        .advanced_options = experimental::KernelAdvancedOptions{.compile_time_varargs = {counter_address}},
    };
}

static tt_metal::Program create_counter_program(
    distributed::MeshDevice& mesh_device, const CoreRangeSet& cores, uint32_t counter_address) {
    const KernelSpec counter_kernel = make_counter_kernel_spec(counter_address, DataMovementProcessor::RISCV_0);
    const ProgramSpec spec{
        .name = "local_counter_increment",
        .kernels = {counter_kernel},
        .work_units = {WorkUnitSpec{.name = "counter", .kernels = {counter_kernel.unique_id}, .target_nodes = cores}},
    };
    return Program(mesh_device, spec);
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceCBAllocation) {
    auto mesh_device = devices_[0];
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "legacy circular buffers are not usable on Quasar: legacy kernels are rejected and Metal 2.0 "
                        "programs take DFBs";
    }
    CoreRangeSet sharded_cores_1 = CoreRange({0, 0}, {2, 2});
    SubDevice sub_device_1(std::array{sharded_cores_1});
    auto sub_device_manager_1 = mesh_device->create_sub_device_manager({sub_device_1}, k_local_l1_size);
    DeviceAddr l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    DeviceAddr l1_max_size = mesh_device->l1_size_per_core();
    DeviceAddr l1_total_size = l1_max_size - l1_unreserved_base;
    mesh_device->load_sub_device_manager(sub_device_manager_1);
    // Program-local CBs are DRAM-aligned from persistent high-water. Leave three
    // local-L1 slots so a 1x CB fits and a 4x CB overlaps the top-down global buffer.
    uint32_t global_buffer_size = l1_total_size - (k_local_l1_size * 3);
    ShardSpecBuffer global_shard_spec_buffer =
        ShardSpecBuffer(sharded_cores_1, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {sharded_cores_1.num_cores(), 1});

    distributed::ReplicatedBufferConfig replicated_config_1 = {
        sharded_cores_1.num_cores() * global_buffer_size,
    };
    distributed::DeviceLocalBufferConfig local_config_1 = {
        .page_size = global_buffer_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(global_shard_spec_buffer, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };
    auto global_buffer = distributed::MeshBuffer::create(replicated_config_1, local_config_1, mesh_device.get());
    Program program = CreateProgram(*mesh_device);

    uint32_t src0_cb_index = tt::CBIndex::c_0;
    tt::tt_metal::CircularBufferConfig cb_src0_config =
        tt::tt_metal::CircularBufferConfig(k_local_l1_size, {{src0_cb_index, tt::DataFormat::Float16_b}})
            .set_page_size(src0_cb_index, hal::get_l1_alignment());
    auto cb_src0 = tt::tt_metal::CreateCircularBuffer(program, sharded_cores_1, cb_src0_config);

    program.impl().prepare_ephemeral_allocation(mesh_device.get());
    program.impl().allocate_circular_buffers(mesh_device.get());
    program.impl().validate_circular_buffer_region(mesh_device.get());
    UpdateCircularBufferTotalSize(program, cb_src0, k_local_l1_size * 4);
    program.impl().prepare_ephemeral_allocation(mesh_device.get());
    program.impl().allocate_circular_buffers(mesh_device.get());
    EXPECT_THROW(program.impl().validate_circular_buffer_region(mesh_device.get()), std::exception);
    global_buffer.reset();
    program.impl().validate_circular_buffer_region(mesh_device.get());
    program.impl().compile_and_allocate(mesh_device.get(), false);
    program.impl().compile_and_allocate(mesh_device.get(), false);  // cached layout, still no L1 collision
    ShardSpecBuffer local_shard_spec_buffer =
        ShardSpecBuffer(sharded_cores_1, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {sharded_cores_1.num_cores(), 1});
    distributed::DeviceLocalBufferConfig local_config_2 = {
        .page_size = global_buffer_size,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(local_shard_spec_buffer, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };

    auto local_buffer = distributed::MeshBuffer::create(replicated_config_1, local_config_2, mesh_device.get());
    EXPECT_THROW(program.impl().validate_circular_buffer_region(mesh_device.get()), std::exception);
    EXPECT_THROW(program.impl().compile_and_allocate(mesh_device.get(), false), std::exception);
    UpdateCircularBufferTotalSize(program, cb_src0, k_local_l1_size / 4);
    program.impl().prepare_ephemeral_allocation(mesh_device.get());
    program.impl().allocate_circular_buffers(mesh_device.get());
    program.impl().validate_circular_buffer_region(mesh_device.get());
    EXPECT_NO_THROW(program.impl().compile_and_allocate(mesh_device.get(), false));
    EXPECT_NO_THROW(program.impl().compile_and_allocate(mesh_device.get(), false));
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(sub_device_manager_1);
}

void test_sub_device_synchronization(distributed::MeshDevice* device) {
    const auto [sub_device_1_cores, sub_device_2_cores] = two_disjoint_core_sets(
        *device,
        CoreRange({0, 0}, {2, 2}),
        CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4})}));
    SubDevice sub_device_1(std::array{sub_device_1_cores});
    SubDevice sub_device_2(std::array{sub_device_2_cores});
    CoreRangeSet sharded_cores_1 = sub_device_1_cores;

    auto sharded_cores_1_vec = corerange_to_cores(sharded_cores_1, std::nullopt, true);
    uint32_t page_size_1 = 32;
    distributed::ReplicatedBufferConfig replicated_config_1 = {
        sharded_cores_1.num_cores() * page_size_1,
    };
    ShardSpecBuffer shard_spec_buffer_1 =
        ShardSpecBuffer(sharded_cores_1, {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {sharded_cores_1.num_cores(), 1});

    distributed::DeviceLocalBufferConfig local_config_1 = {
        .page_size = page_size_1,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec_buffer_1, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = false,
    };
    auto input_1 = tt::test_utils::generate_uniform_random_vector<uint32_t>(
        0, 100, sharded_cores_1.num_cores() * page_size_1 / sizeof(uint32_t));

    std::array sub_device_ids_to_block = {SubDeviceId{0}};

    auto sub_device_manager = device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size);

    std::vector<CoreCoord> physical_cores_1;
    physical_cores_1.reserve(sharded_cores_1_vec.size());
    for (const auto& core : sharded_cores_1_vec) {
        physical_cores_1.push_back(device->worker_core_from_logical_core(core));
    }

    device->load_sub_device_manager(sub_device_manager);

    auto [program, syncer_core, global_semaphore] = create_single_sync_program(device, sub_device_2);
    distributed::MeshWorkload mesh_workload;
    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    mesh_workload.add_program(device_range, std::move(program));
    distributed::EnqueueMeshWorkload(device->mesh_command_queue(), mesh_workload, false);
    device->set_sub_device_stall_group(sub_device_ids_to_block);

    auto buffer_1 = distributed::MeshBuffer::create(replicated_config_1, local_config_1, device);

    // Test blocking synchronize doesn't stall
    distributed::Synchronize(*device, std::nullopt);

    // Test blocking write buffer doesn't stall
    distributed::EnqueueWriteMeshBuffer(device->mesh_command_queue(), buffer_1, input_1, true);

    // Test record event won't cause a stall

    auto event = device->mesh_command_queue().enqueue_record_event_to_host();
    distributed::Synchronize(*device, std::nullopt);

    // Test blocking read buffer doesn't stall
    std::vector<uint32_t> output_1;
    distributed::ReadShard(device->mesh_command_queue(), output_1, buffer_1, zero_coord, true);
    EXPECT_EQ(input_1, output_1);
    const auto device_id = device->get_device_ids()[0];
    auto input_1_it = input_1.begin();
    for (const auto& physical_core : physical_cores_1) {
        auto readback = tt::tt_metal::MetalContext::instance().get_cluster().read_core(
            device_id, physical_core, buffer_1->address(), page_size_1);
        EXPECT_TRUE(std::equal(input_1_it, input_1_it + page_size_1 / sizeof(uint32_t), readback.begin()));
        input_1_it += page_size_1 / sizeof(uint32_t);
    }
    auto sem_addr = global_semaphore.address();
    auto physical_syncer_core = device->worker_core_from_logical_core(syncer_core);
    tt::tt_metal::MetalContext::instance().get_cluster().write_core(
        device_id, physical_syncer_core, std::vector<uint32_t>{1}, sem_addr);

    // Full synchronization
    device->reset_sub_device_stall_group();
    distributed::Finish(device->mesh_command_queue());
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceSynchronization) {
    if (!has_at_least_worker_cores(*devices_[0], 2)) {
        GTEST_SKIP();
    }
    test_sub_device_synchronization(devices_[0].get());
}

TEST_F(UnitMeshMultiCQSingleDeviceFixture, TensixTestMultiCQSubDeviceSynchronization) {
    if (!has_at_least_worker_cores(*device_, 2)) {
        GTEST_SKIP();
    }
    test_sub_device_synchronization(device_.get());
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceBasicPrograms) {
    constexpr uint32_t k_num_iters = 5;
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    const auto [sub_device_1_cores, sub_device_2_cores] = two_disjoint_core_sets(
        *mesh_device,
        CoreRange({0, 0}, {2, 2}),
        CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4})}));
    SubDevice sub_device_1(std::array{sub_device_1_cores});
    SubDevice sub_device_2(std::array{sub_device_2_cores});
    auto sub_device_manager = mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager);

    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    for (uint32_t i = 0; i < k_num_iters; i++) {
        // Create fresh programs for each iteration
        auto [waiter_program, syncer_program, incrementer_program, global_sem] =
            create_basic_sync_program(mesh_device.get(), sub_device_1, sub_device_2);

        distributed::MeshWorkload waiter_mesh_workload;
        waiter_mesh_workload.add_program(device_range, std::move(waiter_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), waiter_mesh_workload, false);

        mesh_device->set_sub_device_stall_group({{SubDeviceId{0}}});

        // Test blocking on one sub-device
        distributed::MeshWorkload syncer_mesh_workload;
        syncer_mesh_workload.add_program(device_range, std::move(syncer_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), syncer_mesh_workload, true);

        distributed::MeshWorkload incrementer_mesh_workload;
        incrementer_mesh_workload.add_program(device_range, std::move(incrementer_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), incrementer_mesh_workload, false);

        mesh_device->reset_sub_device_stall_group();
    }
    distributed::Synchronize(*mesh_device, std::nullopt);
    ReadMeshDeviceProfilerResults(*mesh_device);
}

TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceBasicProgramsReuse) {
    constexpr uint32_t k_num_iters = 5;
    auto mesh_device = devices_[0];
    if (!worker_grid(*mesh_device).contains(CoreRange({0, 0}, {6, 6}))) {
        GTEST_SKIP();
    }
    SubDevice sub_device_1(std::array{CoreRangeSet(CoreRange({0, 0}, {2, 2}))});
    SubDevice sub_device_2(std::array{CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4})})});
    // sub-device 3 and 4 are supersets of sub-device 1 and 2 respectively
    SubDevice sub_device_3(std::array{CoreRangeSet(std::vector{CoreRange({0, 0}, {2, 2}), CoreRange({5, 5}, {5, 5})})});
    SubDevice sub_device_4(std::array{
        CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4}), CoreRange({6, 6}, {6, 6})})});
    auto sub_device_manager_1 = mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size);
    auto sub_device_manager_2 = mesh_device->create_sub_device_manager({sub_device_4, sub_device_3}, k_local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager_1);

    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // Run programs on sub-device manager 1
    for (uint32_t i = 0; i < k_num_iters; i++) {
        // Create fresh programs for each iteration
        auto [waiter_program, syncer_program, incrementer_program, global_sem] =
            create_basic_sync_program(mesh_device.get(), sub_device_1, sub_device_2);

        distributed::MeshWorkload waiter_mesh_workload;
        waiter_mesh_workload.add_program(device_range, std::move(waiter_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), waiter_mesh_workload, false);

        mesh_device->set_sub_device_stall_group({{SubDeviceId{0}}});

        // Test blocking on one sub-device
        distributed::MeshWorkload syncer_mesh_workload;
        syncer_mesh_workload.add_program(device_range, std::move(syncer_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), syncer_mesh_workload, true);

        distributed::MeshWorkload incrementer_mesh_workload;
        incrementer_mesh_workload.add_program(device_range, std::move(incrementer_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), incrementer_mesh_workload, false);

        mesh_device->reset_sub_device_stall_group();
    }
    distributed::Synchronize(*mesh_device, std::nullopt);

    // Rerun programs on sub-device manager 2
    mesh_device->load_sub_device_manager(sub_device_manager_2);
    for (uint32_t i = 0; i < k_num_iters; i++) {
        // Create fresh programs for each iteration
        auto [waiter_program, syncer_program, incrementer_program, global_sem] =
            create_basic_sync_program(mesh_device.get(), sub_device_1, sub_device_2);

        distributed::MeshWorkload waiter_mesh_workload;
        waiter_mesh_workload.add_program(device_range, std::move(waiter_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), waiter_mesh_workload, false);

        mesh_device->set_sub_device_stall_group({{SubDeviceId{1}}});

        // Test blocking on one sub-device
        distributed::MeshWorkload syncer_mesh_workload;
        syncer_mesh_workload.add_program(device_range, std::move(syncer_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), syncer_mesh_workload, true);

        distributed::MeshWorkload incrementer_mesh_workload;
        incrementer_mesh_workload.add_program(device_range, std::move(incrementer_program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), incrementer_mesh_workload, false);

        mesh_device->reset_sub_device_stall_group();
    }
    distributed::Synchronize(*mesh_device, std::nullopt);
    ReadMeshDeviceProfilerResults(*mesh_device);
}

// Ensure each core in the sub device aware of their own logical coordinate. Same binary used in multiple sub devices.
TEST_F(UnitMeshCQSingleCardProgramFixture, TensixTestSubDeviceMyLogicalCoordinates) {
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    // Make 2 sub devices.
    // origin means top left.
    // for sub_device_1 = 0,0. so relative coordinates are the same as logical.
    // for sub_device_2 = 3,3. so relative coordinates are offset by x=3,y=3 from logical.
    const auto [first_cores, second_cores] = two_disjoint_core_sets(
        *mesh_device,
        CoreRange({0, 0}, {2, 2}),
        CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {6, 6})}));
    SubDevice sub_device_1(std::array{first_cores});
    SubDevice sub_device_2(std::array{second_cores});

    auto sub_device_manager = mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager);

    const auto sub_device_1_cores = mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, SubDeviceId{0});
    const auto sub_device_2_cores = mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, SubDeviceId{1});

    uint32_t cb_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // Start kernels on each sub device and verify their coordinates
    Program program_1 = make_single_kernel_program(
        *mesh_device,
        "read_my_coordinates",
        k_coordinates_kernel_path,
        sub_device_1_cores,
        {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0},
        {{"results_addr", cb_addr}});
    Program program_2 = make_single_kernel_program(
        *mesh_device,
        "read_my_coordinates",
        k_coordinates_kernel_path,
        sub_device_2_cores,
        {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1},
        {{"results_addr", cb_addr}});

    distributed::MeshWorkload mesh_workload_1;
    mesh_workload_1.add_program(device_range, std::move(program_1));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), mesh_workload_1, false);

    distributed::MeshWorkload mesh_workload_2;
    mesh_workload_2.add_program(device_range, std::move(program_2));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), mesh_workload_2, false);

    distributed::Finish(mesh_device->mesh_command_queue());
    mesh_device->reset_sub_device_stall_group();
    distributed::Synchronize(
        *mesh_device, std::nullopt);  // Ensure this CQ is cleared. Each CQ can only work on 1 sub device

    // Check coordinates
    tt::tt_metal::verify_kernel_coordinates(
        HalProgrammableCoreType::TENSIX, sub_device_1_cores, mesh_device.get(), tt::tt_metal::SubDeviceId{0}, cb_addr);
    tt::tt_metal::verify_kernel_coordinates(
        HalProgrammableCoreType::TENSIX, sub_device_2_cores, mesh_device.get(), tt::tt_metal::SubDeviceId{1}, cb_addr);
}

// Ensure the relative coordinate for the worker is updated correctly when it is used for multiple sub device
// configurations
TEST_F(UnitMeshCQSingleCardProgramFixture, TensixTestSubDeviceMyLogicalCoordinatesSubDeviceSwitch) {
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    CoreRangeSet sub_device_1_cores = CoreRange({0, 0}, {2, 2});
    CoreRangeSet sub_device_2_cores = CoreRangeSet(std::vector{CoreRange({3, 3}, {3, 3}), CoreRange({4, 4}, {4, 4})});
    CoreRangeSet sub_device_3_cores = CoreRange({4, 4}, {6, 6});
    CoreRangeSet sub_device_4_cores = CoreRangeSet(std::vector{CoreRange({2, 2}, {2, 2}), CoreRange({3, 3}, {3, 3})});
    if (!worker_grid(*mesh_device).contains(CoreRange({0, 0}, {6, 6}))) {
        std::tie(sub_device_1_cores, sub_device_2_cores) =
            two_disjoint_core_sets(*mesh_device, sub_device_1_cores, sub_device_2_cores);
        sub_device_3_cores = sub_device_2_cores;
        sub_device_4_cores = sub_device_1_cores;
    }
    SubDevice sub_device_1(std::array{sub_device_1_cores});
    SubDevice sub_device_2(std::array{sub_device_2_cores});
    SubDevice sub_device_3(std::array{sub_device_3_cores});
    SubDevice sub_device_4(std::array{sub_device_4_cores});
    std::vector<SubDeviceManagerId> sub_device_managers{
        mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size),
        mesh_device->create_sub_device_manager({sub_device_3, sub_device_4}, k_local_l1_size),
    };

    uint32_t cb_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    for (int i = 0; i < sub_device_managers.size(); ++i) {
        mesh_device->load_sub_device_manager(sub_device_managers[i]);
        const auto sub_device_cores = mesh_device->worker_cores(HalProgrammableCoreType::TENSIX, SubDeviceId{i});

        Program program = make_single_kernel_program(
            *mesh_device,
            "read_my_coordinates",
            k_coordinates_kernel_path,
            sub_device_cores,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0},
            {{"results_addr", cb_addr}});

        distributed::MeshWorkload mesh_workload;
        mesh_workload.add_program(device_range, std::move(program));
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), mesh_workload, false);

        distributed::Finish(mesh_device->mesh_command_queue());
        mesh_device->reset_sub_device_stall_group();
        distributed::Synchronize(
            *mesh_device,
            mesh_device->mesh_command_queue(0));  // Ensure this CQ is cleared. Each CQ can only work on 1 sub device

        // Check coordinates
        tt::tt_metal::verify_kernel_coordinates(
            HalProgrammableCoreType::TENSIX,
            sub_device_cores,
            mesh_device.get(),
            tt::tt_metal::SubDeviceId{i},
            cb_addr);
    }
}

// Test that RTAs will be correctly updated when using the same program on multiple subdevice managers.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceProgramReuseRtas) {
    constexpr uint32_t k_num_iters = 5;
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    const auto [sub_device_1_cores, sub_device_2_cores] =
        two_disjoint_core_sets(*mesh_device, CoreRange({0, 0}, {2, 2}), CoreRange({3, 3}, {3, 3}));
    SubDevice sub_device_1(std::array{sub_device_1_cores});
    SubDevice sub_device_2(std::array{sub_device_2_cores});
    // Sub device IDs are swapped between the two sub device managers.
    auto sub_device_manager_1 = mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size);
    auto sub_device_manager_2 = mesh_device->create_sub_device_manager({sub_device_2, sub_device_1}, k_local_l1_size);

    uint32_t l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    const CoreCoord core = sub_device_2_cores.ranges().front().start_coord;
    std::array<uint32_t, 1> unique_runtime_args = {101};
    std::array<uint32_t, 1> common_runtime_args = {201};

    for (size_t i = 0; i < k_num_iters; i++) {
        for (const auto& sub_device_manager : {sub_device_manager_1, sub_device_manager_2}) {
            mesh_device->load_sub_device_manager(sub_device_manager);
            unique_runtime_args[0] += 1;
            common_runtime_args[0] += 2;

            // Create fresh program for each iteration and set runtime args
            auto create_program_with_args = [&]() {
                const KernelSpecName kernel_name{"add_two_ints"};
                const ProgramSpec spec{
                    .name = "add_common_and_unique_rta",
                    .kernels = {KernelSpec{
                        .unique_id = kernel_name,
                        .source = "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints_2_0.cpp",
                        .num_threads = 1,
                        .compile_time_args = {{"l1_address", l1_unreserved_base}},
                        .runtime_arg_schema = {.runtime_arg_names = {"a"}, .common_runtime_arg_names = {"b"}},
                        .hw_config =
                            DataMovementHardwareConfig{
                                .config_1xx =
                                    DataMovementHardwareConfig::DataMovement1XXConfig{
                                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default},
                            }}},
                    .work_units = {WorkUnitSpec{
                        .name = "add_two_ints", .kernels = {kernel_name}, .target_nodes = NodeCoord(core)}},
                };
                tt_metal::Program program = Program(*mesh_device, spec);
                program.set_program_run_args(ProgramRunArgs{
                    .kernel_run_args = {ProgramRunArgs::KernelRunArgs{
                        .kernel = kernel_name,
                        .runtime_arg_values = MakeRuntimeArgsForSingleNode(core, {{"a", unique_runtime_args[0]}}),
                        .common_runtime_arg_values = {{"b", common_runtime_args[0]}}}}});
                return program;
            };

            // Enqueue twice to ensure waits are correct.
            distributed::MeshWorkload mesh_workload_1;
            mesh_workload_1.add_program(device_range, create_program_with_args());
            distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), mesh_workload_1, false);

            distributed::MeshWorkload mesh_workload_2;
            mesh_workload_2.add_program(device_range, create_program_with_args());
            distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), mesh_workload_2, false);

            distributed::Synchronize(*mesh_device, std::nullopt);
            std::vector<uint32_t> kernel_result;
            slow_dispatch::ReadFromL1(*mesh_device, core, l1_unreserved_base, sizeof(int), kernel_result);
            EXPECT_EQ(kernel_result[0], unique_runtime_args[0] + common_runtime_args[0]);
        }
    }
}

TEST_F(UnitMeshMultiCQSingleDeviceFixture, TensixTestSubDeviceCQOwnership) {
    auto mesh_device = device_;
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    const auto [sub_device_1_cores, sub_device_2_cores] =
        two_disjoint_core_sets(*mesh_device, CoreRange({0, 0}, {2, 2}), CoreRange({3, 3}, {3, 3}));
    SubDevice sub_device_1(std::array{sub_device_1_cores});
    SubDevice sub_device_2(std::array{sub_device_2_cores});
    // Sub device IDs are swapped between the two sub device managers.
    auto sub_device_manager = mesh_device->create_sub_device_manager({sub_device_1, sub_device_2}, k_local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager);

    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    distributed::MeshWorkload mesh_workload_1;
    mesh_workload_1.add_program(device_range, create_blank_program(*mesh_device, sub_device_1_cores));

    distributed::MeshWorkload mesh_workload_2;
    mesh_workload_2.add_program(device_range, create_blank_program(*mesh_device, sub_device_2_cores));

    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload_1, false);
    std::array sub_device_ids_for_event = {SubDeviceId{1}};
    auto early_event = mesh_device->mesh_command_queue(1).enqueue_record_event_to_host(sub_device_ids_for_event);
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(1), mesh_workload_2, false);

    // CQ 0 owns sub device 1, CQ 1 owns sub device 2.
    // This should throw because program_1 targets sub device 1 which is owned by CQ 0
    EXPECT_THROW(
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(1), mesh_workload_1, false), std::exception);

    // Finish allows transfering ownership of sub device 1.
    distributed::Finish(mesh_device->mesh_command_queue(0));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(1), mesh_workload_1, false);

    // CQ 1 owns sub devices 1 and 2.
    // This should throw because program_2 targets sub device 2 which is now owned by CQ 1
    EXPECT_THROW(
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload_2, false), std::exception);
    // Waiting on an event before the last program was queued does not allow transferring ownership of sub device 2.
    mesh_device->mesh_command_queue(0).enqueue_wait_for_event(early_event);
    EXPECT_THROW(
        distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload_2, false), std::exception);

    // Later event allows transferring ownership of sub device 2 to CQ 0
    auto event1 = mesh_device->mesh_command_queue(1).enqueue_record_event_to_host(sub_device_ids_for_event);
    auto event2 = mesh_device->mesh_command_queue(1).enqueue_record_event_to_host(sub_device_ids_for_event);
    log_info(tt::LogTest, "waiting on event2");
    mesh_device->mesh_command_queue(0).enqueue_wait_for_event(event2);
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload_2, false);

    distributed::Synchronize(*mesh_device, std::nullopt);

    // Synchronize allows transferring ownership of either subdevice.
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), mesh_workload_1, false);
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(1), mesh_workload_2, false);

    distributed::Finish(mesh_device->mesh_command_queue(0));
    distributed::Finish(mesh_device->mesh_command_queue(1));
}

// A trace replay moves the workers' go and launch state by an amount the host computes rather than observes (the
// replay's reset go plus the traced program gos), and the next CQ to take ownership of the sub-device continues from
// that state. Replay on one CQ, hand the sub-device to the other CQ (and back), and count how many times every core
// actually ran: state the new owner gets wrong drops or repeats a go, leaving the count off (or hanging the wait).
TEST_F(UnitMeshMultiCQSingleDeviceTraceFixture, TensixTestSubDeviceCQOwnershipAfterTraceReplay) {
    if (this->num_cqs_ != 2) {
        GTEST_SKIP() << "This test must be run with TT_METAL_GTEST_NUM_HW_CQS=2";
    }
    CreateDevice(16384);
    auto mesh_device = device_;

    const CoreRange worker_range = worker_grid(*mesh_device).intersection(CoreRange({0, 0}, {2, 2})).value();
    SubDevice sub_device(std::array{CoreRangeSet(worker_range)});
    auto sub_device_manager = mesh_device->create_sub_device_manager({sub_device}, k_local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager);

    const uint32_t counter_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> zero = {0};
        slow_dispatch::WriteToL1(*mesh_device, core, counter_addr, zero);
    }

    distributed::MeshWorkload workload;
    workload.add_program(device_range_, create_counter_program(*mesh_device, worker_range, counter_addr));

    auto& cq0 = mesh_device->mesh_command_queue(0);
    auto& cq1 = mesh_device->mesh_command_queue(1);
    uint32_t expected_runs = 0;

    // Compile and run once on CQ 0, then capture a trace of several launches on CQ 0.
    distributed::EnqueueMeshWorkload(cq0, workload, false);
    expected_runs += 1;
    constexpr uint32_t k_programs_in_trace = 3;
    auto trace_id = mesh_device->begin_mesh_trace(cq0);
    for (uint32_t i = 0; i < k_programs_in_trace; i++) {
        distributed::EnqueueMeshWorkload(cq0, workload, false);
    }
    mesh_device->end_mesh_trace(cq0, trace_id);

    // Replay on CQ 0, then hand the sub-device to CQ 1, which continues from the state the replays left.
    constexpr uint32_t k_replays = 2;
    for (uint32_t i = 0; i < k_replays; i++) {
        mesh_device->replay_mesh_trace(cq0, trace_id, false);
        expected_runs += k_programs_in_trace;
    }
    distributed::Finish(cq0);
    for (uint32_t i = 0; i < 2; i++) {
        distributed::EnqueueMeshWorkload(cq1, workload, false);
        expected_runs += 1;
    }
    distributed::Finish(cq1);

    // And back: CQ 0 retakes the sub-device through the replay path, then CQ 1 retakes it right after that replay.
    mesh_device->replay_mesh_trace(cq0, trace_id, false);
    expected_runs += k_programs_in_trace;
    distributed::Finish(cq0);
    distributed::EnqueueMeshWorkload(cq1, workload, false);
    expected_runs += 1;
    distributed::Finish(cq1);

    distributed::Synchronize(*mesh_device, std::nullopt);
    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> counter;
        slow_dispatch::ReadFromL1(*mesh_device, core, counter_addr, sizeof(uint32_t), counter);
        EXPECT_EQ(counter[0], expected_runs) << "core " << core.str();
    }
    mesh_device->release_mesh_trace(trace_id);
}

// A trace captured on one CQ can be replayed on another. Its programs' workers must report done to the replaying CQ:
// reporting to the capturing CQ's dispatcher leaves the replaying CQ waiting for completions that never arrive.
// Capture on CQ 0, replay on CQ 1 and on CQ 0 in turn, and count how many times every core ran.
TEST_F(UnitMeshMultiCQSingleDeviceTraceFixture, TensixTestTraceReplayOnOtherCQ) {
    if (this->num_cqs_ != 2) {
        GTEST_SKIP() << "This test must be run with TT_METAL_GTEST_NUM_HW_CQS=2";
    }
    CreateDevice(16384);
    auto mesh_device = device_;

    const CoreRange worker_range = worker_grid(*mesh_device).intersection(CoreRange({0, 0}, {2, 2})).value();
    const uint32_t counter_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> zero = {0};
        slow_dispatch::WriteToL1(*mesh_device, core, counter_addr, zero);
    }

    distributed::MeshWorkload workload;
    workload.add_program(device_range_, create_counter_program(*mesh_device, worker_range, counter_addr));

    auto& cq0 = mesh_device->mesh_command_queue(0);
    auto& cq1 = mesh_device->mesh_command_queue(1);
    uint32_t expected_runs = 0;

    // Compile and run once on CQ 0, then capture a trace of several launches on CQ 0.
    distributed::EnqueueMeshWorkload(cq0, workload, false);
    expected_runs += 1;
    constexpr uint32_t k_programs_in_trace = 3;
    auto trace_id = mesh_device->begin_mesh_trace(cq0);
    for (uint32_t i = 0; i < k_programs_in_trace; i++) {
        distributed::EnqueueMeshWorkload(cq0, workload, false);
    }
    mesh_device->end_mesh_trace(cq0, trace_id);
    distributed::Finish(cq0);

    constexpr uint32_t k_rounds = 2;
    for (uint32_t i = 0; i < k_rounds; i++) {
        mesh_device->replay_mesh_trace(cq1, trace_id, false);
        expected_runs += k_programs_in_trace;
        distributed::Finish(cq1);
        mesh_device->replay_mesh_trace(cq0, trace_id, false);
        expected_runs += k_programs_in_trace;
        distributed::Finish(cq0);
    }

    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> counter;
        slow_dispatch::ReadFromL1(*mesh_device, core, counter_addr, sizeof(uint32_t), counter);
        EXPECT_EQ(counter[0], expected_runs) << "core " << core.str();
    }
    mesh_device->release_mesh_trace(trace_id);
}

// A CQ that takes over a sub-device with an enqueue that sends the workers no go (an empty program) must still get the
// done signals of its next program. Otherwise that program reports done to the previous owner and the CQ's finish
// never completes.
TEST_F(UnitMeshMultiCQSingleDeviceFixture, TensixTestCQOwnershipTakenByEmptyWorkload) {
    auto mesh_device = device_;
    auto& cq0 = mesh_device->mesh_command_queue(0);
    auto& cq1 = mesh_device->mesh_command_queue(1);

    distributed::MeshWorkload blank_workload;
    blank_workload.add_program(device_range_, create_blank_program(*mesh_device, CoreRange({0, 0}, {0, 0})));
    distributed::MeshWorkload empty_workload;
    empty_workload.add_program(device_range_, tt_metal::CreateProgram(*mesh_device));

    distributed::EnqueueMeshWorkload(cq0, blank_workload, false);
    distributed::Finish(cq0);
    distributed::EnqueueMeshWorkload(cq1, empty_workload, false);
    distributed::EnqueueMeshWorkload(cq1, blank_workload, false);
    distributed::Finish(cq1);
}

// A CQ that takes over a sub-device by waiting on the previous owner's event must not redirect the done signals of the
// previous owner's still-running programs: a worker still running the previous owner's program would report done to
// the new owner, and the previous owner's event would never complete. Block one core on CQ 0, hand the sub-device to
// CQ 1 through an event, and give CQ 1 time to run ahead before releasing the core.
TEST_F(UnitMeshMultiCQSingleDeviceFixture, TensixTestCQOwnershipHandoffBehindRunningProgram) {
    auto mesh_device = device_;
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    auto& cq0 = mesh_device->mesh_command_queue(0);
    auto& cq1 = mesh_device->mesh_command_queue(1);

    const CoreCoord blocked_core{0, 0};
    auto semaphore = CreateGlobalSemaphore(*mesh_device, CoreRangeSet(CoreRange(blocked_core, blocked_core)), 0);
    tt_metal::Program program = create_single_kernel_program(
        *mesh_device,
        "syncer",
        k_syncer_kernel_path,
        CoreRangeSet(CoreRange(blocked_core, blocked_core)),
        DataMovementProcessor::RISCV_0,
        {{"sem_addr", semaphore.address()}});
    distributed::MeshWorkload blocked_workload;
    blocked_workload.add_program(device_range_, std::move(program));
    const CoreRangeSet blank_cores =
        two_disjoint_core_sets(*mesh_device, CoreRange(blocked_core, blocked_core), CoreRange({1, 1}, {1, 1})).second;
    distributed::MeshWorkload blank_workload;
    blank_workload.add_program(device_range_, create_blank_program(*mesh_device, blank_cores));

    distributed::EnqueueMeshWorkload(cq0, blocked_workload, false);
    auto event = cq0.enqueue_record_event_to_host();
    cq1.enqueue_wait_for_event(event);
    distributed::EnqueueMeshWorkload(cq1, blank_workload, false);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_FALSE(distributed::EventQuery(event));

    std::vector<uint32_t> release = {1};
    slow_dispatch::WriteToL1(*mesh_device, blocked_core, semaphore.address(), release);
    distributed::EventSynchronize(event);
    distributed::Finish(cq1);
    distributed::Finish(cq0);
}

// Switching sub-device managers moves cores the outgoing manager left unassigned into a sub-device whose go state the
// switch's reset just touched. They must not take that reset as new work: acking it a second time would leave extra
// counts in the sub-device's completion counter, letting a later wait for workers pass before they finish. Block one
// core's program on a semaphore and check that an event recorded behind it does not complete until the core is
// released.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceSwitchToDefaultNoStrayResetAcks) {
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    auto& cq = mesh_device->mesh_command_queue();

    // Cores outside {0,0}-{2,2} (or outside the first worker, on a smaller grid) are unassigned under this manager.
    const CoreRangeSet assigned_cores =
        two_disjoint_core_sets(*mesh_device, CoreRange({0, 0}, {2, 2}), CoreRange({3, 3}, {3, 3})).first;
    auto sub_device_manager =
        mesh_device->create_sub_device_manager({SubDevice(std::array{assigned_cores})}, k_local_l1_size);
    mesh_device->load_sub_device_manager(sub_device_manager);
    mesh_device->clear_loaded_sub_device_manager();

    const CoreCoord blocked_core{0, 0};
    auto semaphore = CreateGlobalSemaphore(*mesh_device, CoreRangeSet(CoreRange(blocked_core, blocked_core)), 0);
    tt_metal::Program program = create_single_kernel_program(
        *mesh_device,
        "syncer",
        k_syncer_kernel_path,
        CoreRangeSet(CoreRange(blocked_core, blocked_core)),
        DataMovementProcessor::RISCV_0,
        {{"sem_addr", semaphore.address()}});
    distributed::MeshWorkload workload;
    workload.add_program(device_range_, std::move(program));

    distributed::EnqueueMeshWorkload(cq, workload, false);
    auto event = cq.enqueue_record_event_to_host();
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    EXPECT_FALSE(distributed::EventQuery(event));

    std::vector<uint32_t> release = {1};
    slow_dispatch::WriteToL1(*mesh_device, blocked_core, semaphore.address(), release);
    distributed::EventSynchronize(event);
    distributed::Finish(cq);
    mesh_device->remove_sub_device_manager(sub_device_manager);
}

// Single CQ: switching sub-device managers right behind a non-blocking trace replay must not disturb the replay. The
// switch resets every worker's go state, and with one CQ nothing drains on the host first, so the reset has to be
// ordered behind the replay on the device. The workers also move go rows (sub-device 0 -> sub-device 1) across the
// switch. A reset that overtakes the replay is not reliably visible in the final count (the stray runs it causes can
// replay already-consumed launch messages), so the test also samples a worker's go messages from the host while it
// holds the replay's programs on the workers: before they have all run, none may hold a reset.
TEST_F(UnitMeshCQTraceFixture, TensixTestSubDeviceSwitchBehindTraceReplay) {
    CreateDevices(16384);
    auto mesh_device = this->devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    auto& cq = mesh_device->mesh_command_queue();

    const auto [worker_cores, other_cores] =
        two_disjoint_core_sets(*mesh_device, CoreRange({0, 0}, {2, 2}), CoreRange({3, 3}, {3, 3}));
    const CoreRange worker_range = worker_cores.bounding_box();
    const CoreRange other_range = other_cores.bounding_box();
    auto manager_a =
        mesh_device->create_sub_device_manager({SubDevice(std::array{CoreRangeSet(worker_range)})}, k_local_l1_size);
    auto manager_b = mesh_device->create_sub_device_manager(
        {SubDevice(std::array{CoreRangeSet(other_range)}), SubDevice(std::array{CoreRangeSet(worker_range)})},
        k_local_l1_size);
    mesh_device->load_sub_device_manager(manager_a);

    const uint32_t counter_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
    // While this word is 0 on a worker, the slow program's launches stay on that worker.
    const uint32_t release_addr = counter_addr + hal::get_l1_alignment();
    auto write_workers_l1 = [&](uint32_t addr, uint32_t value) {
        for (const CoreCoord& core : worker_range) {
            std::vector<uint32_t> word = {value};
            slow_dispatch::WriteToL1(*mesh_device, core, addr, word);
        }
    };
    constexpr uint32_t k_hold = 0;
    constexpr uint32_t k_release = 1;
    write_workers_l1(counter_addr, 0);
    write_workers_l1(release_addr, k_release);

    // A counter on RISCV_1, optionally alongside a wait on RISCV_0 that keeps each launch on the workers until the
    // host releases it.
    auto make_counter_workload = [&](std::optional<uint32_t> wait_release_addr) {
        const KernelSpec counter_kernel = make_counter_kernel_spec(counter_addr, DataMovementProcessor::RISCV_1);
        const KernelSpecName wait_kernel_name{"wait_for_host_release"};
        ProgramSpec spec{
            .name = "local_counter_increment",
            .kernels = {counter_kernel},
            .work_units = {WorkUnitSpec{
                .name = "counter", .kernels = {counter_kernel.unique_id}, .target_nodes = CoreRangeSet(worker_range)}},
        };
        if (wait_release_addr.has_value()) {
            spec.kernels.push_back(KernelSpec{
                .unique_id = wait_kernel_name,
                .source = "tests/tt_metal/tt_metal/test_kernels/misc/sub_device/wait_for_host_release.cpp",
                .num_threads = 1,
                .runtime_arg_schema = {.runtime_arg_names = {"release_addr"}},
                .hw_config = DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default},
                }});
            spec.work_units.front().kernels.push_back(wait_kernel_name);
        }
        tt_metal::Program program = Program(*mesh_device, spec);
        if (wait_release_addr.has_value()) {
            ProgramRunArgs::KernelRunArgs wait_run_args{.kernel = wait_kernel_name};
            for (const CoreCoord& core : worker_range) {
                AddRuntimeArgsForNode(wait_run_args.runtime_arg_values, core, {{"release_addr", *wait_release_addr}});
            }
            program.set_program_run_args(ProgramRunArgs{.kernel_run_args = {std::move(wait_run_args)}});
        }
        distributed::MeshWorkload workload;
        workload.add_program(device_range_, std::move(program));
        return workload;
    };
    auto slow_workload = make_counter_workload(release_addr);
    auto workload_b = make_counter_workload(std::nullopt);
    uint32_t expected_runs = 0;

    // Compile under manager A, then capture several launches of the slow counter.
    distributed::EnqueueMeshWorkload(cq, slow_workload, false);
    expected_runs += 1;
    constexpr uint32_t k_programs_in_trace = 4;
    auto trace_id = mesh_device->begin_mesh_trace(cq);
    for (uint32_t i = 0; i < k_programs_in_trace; i++) {
        distributed::EnqueueMeshWorkload(cq, slow_workload, false);
    }
    mesh_device->end_mesh_trace(cq, trace_id);

    // Under manager A the workers are in sub-device 0, whose go ring is the first one at GO_MSG. The switch's reset
    // goes to the slot of the host's launch message write pointer, so the whole ring is probed.
    const CoreCoord probe_core = worker_range.start_coord;
    const auto& hal = MetalContext::instance().hal();
    const uint32_t go_ring_addr = hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::GO_MSG);
    auto go_ring = hal.get_dev_msgs_factory(HalProgrammableCoreType::TENSIX).create<dev_msgs::go_ring_t>();

    constexpr uint32_t k_iters = 3;
    for (uint32_t i = 0; i < k_iters; i++) {
        // Hold the replay's launches. They are released by a direct L1 write: the CQ is behind them.
        write_workers_l1(release_addr, k_hold);
        mesh_device->replay_mesh_trace(cq, trace_id, false);
        expected_runs += k_programs_in_trace;
        mesh_device->load_sub_device_manager(manager_b);
        // Read the go messages before the counter: the counter only grows, so a short count means the replay was
        // still running when the go messages were read.
        std::vector<uint32_t> go_words;
        std::vector<uint32_t> counter;
        slow_dispatch::ReadFromL1(*mesh_device, probe_core, go_ring_addr, go_ring.size(), go_words);
        slow_dispatch::ReadFromL1(*mesh_device, probe_core, counter_addr, sizeof(uint32_t), counter);
        std::memcpy(go_ring.data(), go_words.data(), go_ring.size());
        EXPECT_LT(counter[0], expected_runs) << "the replay ran to completion while held";
        auto slots = go_ring.view().slot();
        for (uint32_t slot = 0; slot < slots.size(); slot++) {
            const uint32_t signal = slots[slot].signal();
            EXPECT_TRUE(
                signal != dev_msgs::RUN_MSG_RESET_READ_PTR && signal != dev_msgs::RUN_MSG_RESET_READ_PTR_FROM_HOST)
                << "go message in slot " << slot << " reset while the replay was still running (signal " << signal
                << ", counter " << counter[0] << " of " << expected_runs << ")";
        }
        write_workers_l1(release_addr, k_release);
        distributed::EnqueueMeshWorkload(cq, workload_b, false);
        expected_runs += 1;
        // The trace belongs to the manager it was captured under.
        mesh_device->load_sub_device_manager(manager_a);
    }
    distributed::Finish(cq);

    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> counter;
        slow_dispatch::ReadFromL1(*mesh_device, core, counter_addr, sizeof(uint32_t), counter);
        EXPECT_EQ(counter[0], expected_runs) << "core " << core.str();
    }
    mesh_device->release_mesh_trace(trace_id);
}

// A sub-device manager switch resets the workers' launch message slot, so whatever slot the workers are on when the
// switch comes, they and the host must agree afterwards. Switch with the workers on every slot of the launch ring (and
// past its end), moving them between sub-devices each time, and count how many times every core ran.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceSwitchFromEveryLaunchSlot) {
    auto mesh_device = devices_[0];
    if (!has_at_least_worker_cores(*mesh_device, 2)) {
        GTEST_SKIP();
    }
    auto& cq = mesh_device->mesh_command_queue();

    const auto [worker_cores, other_cores] =
        two_disjoint_core_sets(*mesh_device, CoreRange({0, 0}, {2, 2}), CoreRange({3, 3}, {3, 3}));
    const CoreRange worker_range = worker_cores.bounding_box();
    const CoreRange other_range = other_cores.bounding_box();
    auto manager_a =
        mesh_device->create_sub_device_manager({SubDevice(std::array{CoreRangeSet(worker_range)})}, k_local_l1_size);
    auto manager_b = mesh_device->create_sub_device_manager(
        {SubDevice(std::array{CoreRangeSet(other_range)}), SubDevice(std::array{CoreRangeSet(worker_range)})},
        k_local_l1_size);
    mesh_device->load_sub_device_manager(manager_a);

    const uint32_t counter_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> zero = {0};
        slow_dispatch::WriteToL1(*mesh_device, core, counter_addr, zero);
    }

    distributed::MeshWorkload workload;
    workload.add_program(device_range_, create_counter_program(*mesh_device, worker_range, counter_addr));

    // One more than the launch message ring depth, so the last round also wraps the ring.
    constexpr uint32_t k_max_programs_before_switch = 9;
    uint32_t expected_runs = 0;
    for (uint32_t programs = 0; programs <= k_max_programs_before_switch; programs++) {
        for (uint32_t i = 0; i < programs; i++) {
            distributed::EnqueueMeshWorkload(cq, workload, false);
            expected_runs++;
        }
        mesh_device->load_sub_device_manager(manager_b);
        distributed::EnqueueMeshWorkload(cq, workload, false);
        expected_runs++;
        mesh_device->load_sub_device_manager(manager_a);
    }
    distributed::Finish(cq);

    for (const CoreCoord& core : worker_range) {
        std::vector<uint32_t> counter;
        slow_dispatch::ReadFromL1(*mesh_device, core, counter_addr, sizeof(uint32_t), counter);
        EXPECT_EQ(counter[0], expected_runs) << "core " << core.str();
    }
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(manager_a);
    mesh_device->remove_sub_device_manager(manager_b);
}

// A program's kernels put it on a sub-device. Fast dispatch also writes each of its semaphores' initial values and each
// circular or dataflow buffer's config into the kernel-config ring of every core the object is placed on, ordered only
// against the programs of the kernels' sub-device: on another sub-device's cores it would overwrite the configs of a
// program running there. So the objects must stay off the cores of other sub-devices.
enum class ProgramObject { semaphore, circular_buffer, dataflow_buffer };

static std::string_view object_name(ProgramObject object) {
    switch (object) {
        case ProgramObject::semaphore: return "semaphore";
        case ProgramObject::circular_buffer: return "circular buffer";
        case ProgramObject::dataflow_buffer: return "dataflow buffer";
    }
    return "";
}

// A blank kernel on core (0, 0), and `object` on `object_cores`.
static Program program_with(
    distributed::MeshDevice& mesh_device, ProgramObject object, const CoreRangeSet& object_cores) {
    const CoreRange kernel_core({0, 0}, {0, 0});
    const std::string blank = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";
    Program program = CreateProgram(mesh_device);
    const KernelHandle kernel = CreateKernel(
        program,
        blank,
        kernel_core,
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    switch (object) {
        case ProgramObject::semaphore: CreateSemaphore(program, object_cores, 0); break;
        case ProgramObject::circular_buffer:
            CreateCircularBuffer(
                program,
                object_cores,
                CircularBufferConfig(2048, {{tt::CBIndex::c_0, tt::DataFormat::Float16_b}})
                    .set_page_size(tt::CBIndex::c_0, 2048));
            break;
        case ProgramObject::dataflow_buffer: {
            const KernelHandle consumer = CreateKernel(
                program,
                blank,
                kernel_core,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});
            const uint32_t dfb = experimental::dfb::CreateDataflowBuffer(
                program, object_cores, experimental::dfb::DataflowBufferConfig{.entry_size = 1024, .num_entries = 2});
            experimental::dfb::BindDataflowBufferToProducerConsumerKernels(program, dfb, kernel, consumer);
            break;
        }
    }
    return program;
}

// Sub-device 0 holds (0, 0)-(2, 2) and sub-device 1 holds (3, 3)-(4, 4); (5, 5) lies in neither.
static SubDeviceManagerId create_split_manager(distributed::MeshDevice& mesh_device) {
    return mesh_device.create_sub_device_manager(
        {SubDevice(std::array{CoreRangeSet(CoreRange({0, 0}, {2, 2}))}),
         SubDevice(std::array{CoreRangeSet(CoreRange({3, 3}, {4, 4}))})},
        k_local_l1_size);
}

// A program whose objects reach another sub-device is refused each time it would be placed under the manager, before
// anything of it is written; with no manager loaded it runs. Objects on cores of the kernels' sub-device that run no
// kernel are fine: every core of a sub-device takes part in each of its programs, so the slot they are written into is
// the program's own. So are objects on cores in no sub-device, where no program runs while the manager is loaded.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceProgramObjectsStayOffOtherSubDevices) {
    using ::testing::AllOf;
    using ::testing::HasSubstr;
    using ::testing::ThrowsMessage;
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar rejects the legacy kernels this test builds its programs from";
    }
    auto mesh_device = devices_[0];
    auto& cq = mesh_device->mesh_command_queue();
    const auto split = create_split_manager(*mesh_device);
    const std::vector<ProgramObject> objects = {
        ProgramObject::semaphore, ProgramObject::circular_buffer, ProgramObject::dataflow_buffer};
    const CoreRangeSet into_sub_device_1(std::vector{CoreRange({0, 0}, {0, 0}), CoreRange({3, 3}, {3, 3})});
    const auto refused = [](ProgramObject object) {
        return ThrowsMessage<std::runtime_error>(AllOf(
            HasSubstr(object_name(object)), HasSubstr("in sub-device 1, outside sub-device 0 where its kernels run")));
    };
    for (const ProgramObject object : objects) {
        SCOPED_TRACE(object_name(object));
        distributed::MeshWorkload workload;
        workload.add_program(device_range_, program_with(*mesh_device, object, into_sub_device_1));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        mesh_device->load_sub_device_manager(split);
        for (int attempt = 0; attempt < 2; ++attempt) {  // a refusal leaves nothing cached
            EXPECT_THAT([&] { distributed::EnqueueMeshWorkload(cq, workload, false); }, refused(object));
            EXPECT_THAT(
                [&] { (void)workload.get_sem_base_addr(mesh_device, CoreCoord{0, 0}, CoreType::WORKER); },
                refused(object));
        }
        mesh_device->clear_loaded_sub_device_manager();
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
    }

    mesh_device->load_sub_device_manager(split);
    for (const ProgramObject object : objects) {
        distributed::MeshWorkload workload;
        workload.add_program(
            device_range_,
            program_with(
                *mesh_device, object, CoreRangeSet(std::vector{CoreRange({0, 0}, {2, 2}), CoreRange({5, 5}, {5, 5})})));
        distributed::EnqueueMeshWorkload(cq, workload, false);
    }
    distributed::Finish(cq);
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(split);
}

// A program's sub-device is derived again from the program once it is compiled, under every manager: one derived before
// would let objects added after it skip the check.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceIdsAreDerivedFromTheCompiledProgram) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar rejects legacy kernels, and only a legacy program takes objects after it is created";
    }
    auto mesh_device = devices_[0];
    const auto split = create_split_manager(*mesh_device);
    const auto whole = mesh_device->create_sub_device_manager(
        {SubDevice(std::array{CoreRangeSet(CoreRange({0, 0}, {4, 4}))})}, k_local_l1_size);
    Program program = CreateProgram(*mesh_device);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        CoreRange({0, 0}, {0, 0}),
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    mesh_device->load_sub_device_manager(split);
    EXPECT_EQ(program.impl().determine_sub_device_ids(mesh_device.get()), std::vector{SubDeviceId{0}});
    CreateSemaphore(program, CoreRangeSet(std::vector{CoreRange({0, 0}, {0, 0}), CoreRange({3, 3}, {3, 3})}), 0);
    mesh_device->load_sub_device_manager(whole);
    program.impl().compile(mesh_device.get());  // its first compile, under another manager
    mesh_device->load_sub_device_manager(split);
    EXPECT_THAT(
        [&] { program.impl().determine_sub_device_ids(mesh_device.get()); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("outside sub-device 0 where its kernels run")));
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(split);
    mesh_device->remove_sub_device_manager(whole);
}

// A Metal 2.0 program is placed when its workload is built, so it is refused then.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceSemaphoreSpecOnAnotherSubDeviceIsRefusedWhenBuilt) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "The kernel below is configured for Wormhole and Blackhole";
    }
    auto mesh_device = devices_[0];
    const auto split = create_split_manager(*mesh_device);
    const KernelSpecName kernel{"blank"};
    const ProgramSpec spec{
        .name = "semaphore_in_another_sub_device",
        .kernels = {KernelSpec{
            .unique_id = kernel,
            .source = KernelSpec::SourceCode{"void kernel_main() {}"},
            .num_threads = 1,
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}}}},
        .semaphores = {SemaphoreSpec{
            .unique_id = SemaphoreSpecName{"spilled"},
            .target_nodes = CoreRangeSet(std::vector{CoreRange({0, 0}, {0, 0}), CoreRange({3, 3}, {3, 3})})}},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {kernel}, .target_nodes = NodeCoord{0, 0}}},
    };
    mesh_device->load_sub_device_manager(split);
    EXPECT_THAT(
        [&] { const distributed::MeshWorkload workload(*mesh_device, spec); },
        ::testing::ThrowsMessage<std::runtime_error>(
            ::testing::HasSubstr("in sub-device 1, outside sub-device 0 where its kernels run")));
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(split);
}

// Kernels on a core in no sub-device have no lane to launch them, so such a program is refused; the refusal names the
// program and those cores.
TEST_F(UnitMeshCQSingleCardFixture, TensixTestSubDeviceKernelsInNoSubDeviceAreRefused) {
    if (arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar rejects the legacy kernel this test builds its program from";
    }
    auto mesh_device = devices_[0];
    const auto split = create_split_manager(*mesh_device);
    Program program = CreateProgram(*mesh_device);
    CreateKernel(
        program,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        CoreRangeSet(std::vector{CoreRange({0, 0}, {0, 0}), CoreRange({5, 5}, {5, 5})}),
        DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});
    const ProgramId id = program.impl().get_id();
    distributed::MeshWorkload workload;
    workload.add_program(device_range_, std::move(program));
    mesh_device->load_sub_device_manager(split);
    EXPECT_THAT(
        [&] { distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, false); },
        ::testing::ThrowsMessage<std::runtime_error>(::testing::AllOf(
            ::testing::HasSubstr("Kernel group cores do not match sub device cores for programmable core type TENSIX"),
            ::testing::HasSubstr("program " + std::to_string(id) + " has kernels on {[5-5 - 5-5]}"),
            ::testing::HasSubstr("in no sub-device of the loaded sub-device manager"))));
    mesh_device->clear_loaded_sub_device_manager();
    mesh_device->remove_sub_device_manager(split);
}

}  // namespace tt::tt_metal
