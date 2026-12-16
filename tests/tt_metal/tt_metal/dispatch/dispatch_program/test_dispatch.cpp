// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This file contains dispatch tests that are (generally) dispatch mode agnostic

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <tt-metalium/mesh/allocator.hpp>
#include <memory>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include "mesh_dispatch_fixture.hpp"
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/dispatch/dispatch_core_manager.hpp"
#include "impl/dispatch/dispatch_query_manager.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/xy_pair.hpp>

#include "impl/program/program_impl.hpp"
#include "tests/tt_metal/tt_metal/common/host_transfer_stats_scope.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "unit_tests_dispatch_utils.hpp"

namespace tt::tt_metal {

using std::vector;

namespace {

Program make_local_memory_program(distributed::MeshDevice& mesh_device, const NodeCoord& node) {
    const std::string kernel_path = "tests/tt_metal/tt_metal/test_kernels/misc/local_mem.cpp";
    const KernelSpecName first_data_movement_kernel{"first_data_movement"};
    const KernelSpecName second_data_movement_kernel{"second_data_movement"};
    const KernelSpecName compute_kernel{"compute"};
    const ProgramSpec spec{
        .name = "init_local_memory",
        .kernels =
            {KernelSpec{
                 .unique_id = first_data_movement_kernel,
                 .source = kernel_path,
                 .hw_config =
                     DataMovementHardwareConfig{
                         .config_1xx =
                             DataMovementHardwareConfig::DataMovement1XXConfig{
                                 .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}}},
             KernelSpec{
                 .unique_id = second_data_movement_kernel,
                 .source = kernel_path,
                 .hw_config =
                     DataMovementHardwareConfig{
                         .config_1xx =
                             DataMovementHardwareConfig::DataMovement1XXConfig{
                                 .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default}}},
             KernelSpec{.unique_id = compute_kernel, .source = kernel_path, .hw_config = ComputeHardwareConfig{}}},
        .work_units = {WorkUnitSpec{
            .name = "work_unit",
            .kernels = {first_data_movement_kernel, second_data_movement_kernel, compute_kernel},
            .target_nodes = node}},
    };
    return Program(mesh_device, spec);
}

Program make_blank_program_with_runtime_args(
    distributed::MeshDevice& mesh_device, const NodeCoord& node, const std::vector<uint32_t>& runtime_args) {
    const KernelSpecName kernel_name{"blank"};
    KernelSpec kernel{
        .unique_id = kernel_name,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        .hw_config = DataMovementHardwareConfig{
            .config_1xx = DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}}};
    ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = kernel_name};
    for (std::size_t arg_index = 0; arg_index < runtime_args.size(); arg_index++) {
        const std::string arg_name = fmt::format("arg_{}", arg_index);
        kernel.runtime_arg_schema.runtime_arg_names.push_back(arg_name);
        AddRuntimeArgsForNode(kernel_run_args.runtime_arg_values, node, {{arg_name, runtime_args[arg_index]}});
    }
    const ProgramSpec spec{
        .name = "host_transfer_stats",
        .kernels = {kernel},
        .work_units = {WorkUnitSpec{.name = "work_unit", .kernels = {kernel_name}, .target_nodes = node}},
    };
    Program program = Program(mesh_device, spec);
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {kernel_run_args};
    program.set_program_run_args(run_args);
    return program;
}

}  // namespace

TEST_F(MeshDispatchFixture, TensixTestInitLocalMemory) {
    // This test will hang/assert if there is a failure

    auto mesh_device = devices_[0];
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    CoreCoord core = {0, 0};
    workload.add_program(device_range, make_local_memory_program(*mesh_device, core));
    this->RunProgram(mesh_device, workload);
}

TEST_F(MeshDispatchFixture, TensixTestHostTransferStatsCountProgramLoads) {
    if (!tt::tt_metal::test::buffer_transfers_recorded()) {
        GTEST_SKIP() << "Program loads are not recorded on this target";
    }
    auto mesh_device = devices_[0];
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const CoreCoord core = {0, 0};
    const std::vector<uint32_t> runtime_args = {1, 2, 3, 4};
    distributed::MeshWorkload workload;
    workload.add_program(device_range, make_blank_program_with_runtime_args(*mesh_device, core, runtime_args));

    tt::tt_metal::test::HostTransferStatsScope transfer_stats;
    constexpr uint32_t num_launches = 2;
    for (uint32_t i = 0; i < num_launches; ++i) {
        this->RunProgram(mesh_device, workload);
    }

    const uint64_t min_config_bytes = num_launches * runtime_args.size() * sizeof(uint32_t);
    const auto no_time = HostTransferStats::Clock::duration::zero();
    if (this->slow_dispatch_) {
        // Slow dispatch rewrites the binaries, config and runtime args on every launch.
        const auto binaries = transfer_stats.totals(HostTransferCategory::ProgramBinariesSlowDispatch);
        EXPECT_GT(binaries.bytes, 0u);
        EXPECT_EQ(binaries.bytes % num_launches, 0u);
        EXPECT_EQ(binaries.transfers, num_launches);
        EXPECT_GT(binaries.busy, no_time);
        const auto config = transfer_stats.totals(HostTransferCategory::ProgramConfigSlowDispatch);
        EXPECT_GT(config.bytes, min_config_bytes);
        EXPECT_GT(config.busy, no_time);
    } else {
        // Fast dispatch uploads the binaries once and stages each launch's commands in the issue queue.
        const auto binaries = transfer_stats.totals(HostTransferCategory::ProgramBinariesFastDispatch);
        EXPECT_GT(binaries.bytes, 0u);
        EXPECT_EQ(binaries.transfers, 1u);
        EXPECT_GT(binaries.busy, no_time);
        const auto config = transfer_stats.totals(HostTransferCategory::ProgramConfigFastDispatch);
        EXPECT_GT(config.bytes, min_config_bytes);
        EXPECT_EQ(config.transfers, num_launches);
        EXPECT_EQ(config.busy, no_time);
        EXPECT_EQ(transfer_stats.totals(HostTransferCategory::BufferWriteFastDispatch).transfers, 0u);
    }
}

class EarlyReturnFixture : public MeshDispatchFixture {
    void SetUp() override {
        tt::tt_metal::MetalContext::instance().rtoptions().set_kernels_early_return(true);
        get_shared_devices().needs_recovery = true;
        MeshDispatchFixture::SetUp();
    }
    void TearDown() override {
        MeshDispatchFixture::TearDown();
        tt::tt_metal::MetalContext::instance().rtoptions().set_kernels_early_return(false);
        get_shared_devices().needs_recovery = true;
    }
};

TEST_F(EarlyReturnFixture, TensixKernelEarlyReturn) {
    for (const auto& mesh_device : devices_) {
        CoreCoord worker{0, 0};
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        // Kernel will block if it doesn't early return.
        workload.add_program(
            device_range,
            make_single_kernel_program(
                *mesh_device,
                "early_return",
                "tests/tt_metal/tt_metal/test_kernels/misc/spin_forever_2_0.cpp",
                CoreRangeSet(CoreRange(worker)),
                {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0}));
        this->RunProgram(mesh_device, workload);
    }
}

namespace {

std::optional<CoreCoord> quasar_dispatch_s_virtual_core(distributed::MeshDevice& mesh_device) {
    auto& metal_context = MetalContext::instance();
    if (!metal_context.get_dispatch_query_manager().dispatch_s_enabled()) {
        return std::nullopt;
    }

    auto& dcm = metal_context.get_dispatch_core_manager();
    const ChipId chip = mesh_device.get_device_ids()[0];
    const uint16_t channel = metal_context.get_cluster().get_assigned_channel_for_device(chip);
    if (!dcm.is_dispatcher_s_core_allocated(chip, channel, /*cq_id=*/0)) {
        return std::nullopt;
    }

    const auto& logical_cxy = dcm.dispatcher_s_core(chip, channel, 0);
    const CoreType core_type = dcm.get_dispatch_core_type();
    return mesh_device.virtual_core_from_logical_core(CoreCoord{logical_cxy.x, logical_cxy.y}, core_type);
}

Program create_quasar_l1_write_program(
    distributed::MeshDevice& mesh_device, const NodeCoord& node, uint32_t l1_address, uint32_t value) {
    const KernelSpecName dm_kernel_name{"dispatch_s_test_dm"};
    KernelSpec dm_kernel_spec{
        .unique_id = dm_kernel_name,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/simple_l1_write.cpp",
        .num_threads = 1,
        .runtime_arg_schema = {.runtime_arg_names = {"address"}, .common_runtime_arg_names = {"value"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    ProgramSpec spec{
        .name = "quasar_dispatch_s_test",
        .kernels = {dm_kernel_spec},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {dm_kernel_name},
            .target_nodes = node,
        }},
    };

    Program program(mesh_device, spec);
    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = dm_kernel_name,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"address", l1_address}}),
        .common_runtime_arg_values = {{"value", value}},
    }};
    program.set_program_run_args(params);
    return program;
}

}  // namespace

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarDispatchSInstantiatedAndRunning) {
    if (getenv("TT_METAL_SLOW_DISPATCH_MODE")) {
        GTEST_SKIP() << "Requires fast dispatch";
    }

    const bool use_tensix_fallback = MetalContext::instance().rtoptions().get_use_quasar_tensix_dispatch_cores();
    if (!use_tensix_fallback && detail::sd_cq_kernel_tests_should_skip(this->device())) {
        GTEST_SKIP() << "No dispatch-engine cores in soc descriptor";
    }

    auto& dispatch_query_manager = MetalContext::instance().get_dispatch_query_manager();
    // Host enables dispatch_s for this config
    ASSERT_TRUE(dispatch_query_manager.dispatch_s_enabled());

    auto& dispatch_core_manager = MetalContext::instance().get_dispatch_core_manager();
    const CoreType dispatch_core_type = dispatch_core_manager.get_dispatch_core_type();
    if (use_tensix_fallback) {
        EXPECT_EQ(dispatch_core_type, CoreType::WORKER);
    } else {
        EXPECT_EQ(dispatch_core_type, CoreType::DISPATCH);
    }

    // dispatch_s is wired in topology/core manager
    const auto dispatch_s_core = quasar_dispatch_s_virtual_core(this->device());
    ASSERT_TRUE(dispatch_s_core.has_value());

    const ChipId chip = this->device().get_device_ids()[0];
    const uint16_t channel = MetalContext::instance().get_cluster().get_assigned_channel_for_device(chip);
    const auto& dispatch_s_logical = dispatch_core_manager.dispatcher_s_core(chip, channel, 0);
    const auto& dispatch_logical = dispatch_core_manager.dispatcher_core(chip, channel, 0);
    // dispatch_s and dispatch share the same logical coord
    EXPECT_EQ(dispatch_s_logical.x, dispatch_logical.x);
    EXPECT_EQ(dispatch_s_logical.y, dispatch_logical.y);

    const NodeCoord worker_node{0, 0};
    const uint32_t l1_address = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    constexpr uint32_t test_value = 0xdeadbeef;
    std::vector<uint32_t> cleared_l1(1, 0);
    slow_dispatch::WriteToL1(this->device(), worker_node, l1_address, cleared_l1);

    auto program = create_quasar_l1_write_program(this->device(), worker_node, l1_address, test_value);
    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> result(1, 0);
    slow_dispatch::ReadFromL1(this->device(), worker_node, l1_address, sizeof(uint32_t), result);
    // End-to-end proof dispatch_s ran: dispatch_hd notifies dispatch_s to multicast the worker go
    // signal; without a functioning dispatch_s the worker kernel never writes L1.
    ASSERT_EQ(result[0], test_value);
}

}  // namespace tt::tt_metal
