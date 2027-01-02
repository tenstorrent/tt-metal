// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This file contains dispatch tests that are (generally) dispatch mode agnostic

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <array>
#include <cstdint>
#include <tt-metalium/mesh/allocator.hpp>
#include <map>
#include <memory>
#include <unordered_set>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include "mesh_dispatch_fixture.hpp"
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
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

// Access to internal API: ProgramImpl::get_cb_base_addr, ProgramImpl::get_cb_size, Eth, EthernetConfig,
// CreateSemaphore with CoreType
#include "impl/program/program_impl.hpp"
#include "impl/kernels/kernel.hpp"
#include "tests/tt_metal/tt_metal/common/host_transfer_stats_scope.hpp"
#include "impl/buffers/semaphore.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "unit_tests_dispatch_utils.hpp"

namespace tt::tt_metal {

using std::vector;

// Test sync w/ semaphores betweeen eth/tensix cores
// Test will hang in the kernel if the sync doesn't work properly
static void test_sems_across_core_types(
    tt::tt_metal::MeshDispatchFixture* fixture,
    vector<std::shared_ptr<distributed::MeshDevice>>& devices,
    bool active_eth) {
    // just something unique...
    constexpr uint32_t eth_sem_init_val = 33;
    constexpr uint32_t tensix_sem_init_val = 102;

    vector<uint32_t> compile_args;
    if (active_eth) {
        compile_args.push_back(static_cast<uint32_t>(tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH));
    } else {
        compile_args.push_back(static_cast<uint32_t>(tt::tt_metal::HalProgrammableCoreType::IDLE_ETH));
    }

    for (const auto& mesh_device : devices) {
        auto* device = mesh_device->impl().get_devices()[0];
        if (not device->is_mmio_capable()) {
            continue;
        }

        auto erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(
            tt::tt_metal::HalProgrammableCoreType::IDLE_ETH);
        if (active_eth) {
            erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(
                tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
        }
        for (uint32_t erisc_idx = 0; erisc_idx < erisc_count; erisc_idx++) {
            log_info(tt::LogTest, "Test {} ethernet DM{}", active_eth ? "active" : "idle", erisc_idx);
            DataMovementProcessor dm_processor = static_cast<DataMovementProcessor>(erisc_idx);

            const auto& eth_cores_unordered =
                active_eth ? device->get_active_ethernet_cores(true) : device->get_inactive_ethernet_cores();

            std::set<CoreCoord> eth_cores(eth_cores_unordered.begin(), eth_cores_unordered.end());
            if (eth_cores.empty()) {
                log_info(
                    tt::LogTest,
                    "No {} ethernet cores found on device {}, skipping",
                    active_eth ? "active" : "idle",
                    device->id());
                continue;
            }

            distributed::MeshWorkload workload;
            auto zero_coord = distributed::MeshCoordinate(0, 0);
            auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
            auto program = tt::tt_metal::CreateProgram(*mesh_device);

            CoreCoord eth_core = *eth_cores.begin();
            CoreCoord phys_eth_core = mesh_device->virtual_core_from_logical_core(eth_core, CoreType::ETH);
            uint32_t eth_sem_id = CreateSemaphore(program, eth_core, eth_sem_init_val, CoreType::ETH);
            auto eth_kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/semaphore_across_core_types.cpp",
                eth_core,
                tt::tt_metal::EthernetConfig{
                    .eth_mode = active_eth ? tt::tt_metal::Eth::RECEIVER : tt::tt_metal::Eth::IDLE,
                    .noc = static_cast<tt_metal::NOC>(dm_processor),
                    .processor = dm_processor,
                    .compile_args = compile_args,
                });

            CoreCoord tensix_core(0, 0);
            CoreCoord phys_tensix_core = mesh_device->worker_core_from_logical_core(tensix_core);
            uint32_t tensix_sem_id = CreateSemaphore(program, tensix_core, tensix_sem_init_val, CoreType::WORKER);
            auto tensix_kernel = CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/semaphore_across_core_types.cpp",
                tensix_core,
                tt::tt_metal::DataMovementConfig{
                    .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt::tt_metal::NOC::RISCV_0_default,
                    .compile_args = compile_args,
                });

            // Set up args
            vector<uint32_t> eth_rtas = {
                tt::tt_metal::MetalContext::instance().hal().noc_xy_encoding(phys_tensix_core.x, phys_tensix_core.y),
                eth_sem_id,
                tensix_sem_id,
                eth_sem_init_val,
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
                0,  // dummy so eth/tensix are different sizes w/ different offsets
            };
            SetRuntimeArgs(program, eth_kernel, eth_core, eth_rtas);

            vector<uint32_t> tensix_rtas = {
                tt::tt_metal::MetalContext::instance().hal().noc_xy_encoding(phys_eth_core.x, phys_eth_core.y),
                tensix_sem_id,
                eth_sem_id,
                tensix_sem_init_val,
            };
            SetRuntimeArgs(program, tensix_kernel, tensix_core, tensix_rtas);
            workload.add_program(device_range, std::move(program));
            fixture->RunProgram(mesh_device, workload);
        }
    }
}

namespace {

// |variant| selects one of two builds of the kernel, which differ in every initial value and constant.
Program make_local_memory_program(distributed::MeshDevice& mesh_device, const NodeCoord& node, uint32_t variant) {
    const std::string kernel_path = "tests/tt_metal/tt_metal/test_kernels/misc/local_mem.cpp";
    const KernelSpec::CompilerOptions compiler_options{.defines = {{"LOCAL_MEM_VARIANT", std::to_string(variant)}}};
    const KernelSpecName first_data_movement_kernel{"first_data_movement"};
    const KernelSpecName second_data_movement_kernel{"second_data_movement"};
    const KernelSpecName compute_kernel{"compute"};
    const ProgramSpec spec{
        .name = "init_local_memory",
        .kernels =
            {KernelSpec{
                 .unique_id = first_data_movement_kernel,
                 .source = kernel_path,
                 .compiler_options = compiler_options,
                 .hw_config =
                     DataMovementHardwareConfig{
                         .config_1xx =
                             DataMovementHardwareConfig::DataMovement1XXConfig{
                                 .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default}}},
             KernelSpec{
                 .unique_id = second_data_movement_kernel,
                 .source = kernel_path,
                 .compiler_options = compiler_options,
                 .hw_config =
                     DataMovementHardwareConfig{
                         .config_1xx =
                             DataMovementHardwareConfig::DataMovement1XXConfig{
                                 .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default}}},
             KernelSpec{
                 .unique_id = compute_kernel,
                 .source = kernel_path,
                 .compiler_options = compiler_options,
                 .hw_config = ComputeHardwareConfig{}}},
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

TEST_F(MeshDispatchFixture, EthTestBlank) {
    if (devices_[0]->ethernet_cores().empty()) {
        GTEST_SKIP() << "the device has no ethernet cores";
    }
    if (not this->slow_dispatch_) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }
    auto mesh_device = devices_[0];
    auto* device = mesh_device->impl().get_devices()[0];
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // TODO: tweak when FD supports idle eth
    const auto& eth_cores_unordered =
        this->slow_dispatch_ ? device->get_inactive_ethernet_cores() : device->get_active_ethernet_cores(true);

    std::set<CoreCoord> eth_cores(eth_cores_unordered.begin(), eth_cores_unordered.end());

    if (!eth_cores.empty()) {
        const auto prog_core_type = this->slow_dispatch_ ? tt::tt_metal::HalProgrammableCoreType::IDLE_ETH
                                                         : tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH;
        const auto erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(prog_core_type);
        for (uint32_t erisc_idx = 0; erisc_idx < erisc_count; erisc_idx++) {
            distributed::MeshWorkload workload;
            log_info(tt::LogTest, "Add ethernet DM{}", erisc_idx);
            DataMovementProcessor dm_processor = static_cast<DataMovementProcessor>(erisc_idx);
            Program program = CreateProgram(*mesh_device);

            CoreCoord eth_core = *eth_cores.begin();
            CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
                eth_core,
                tt::tt_metal::EthernetConfig{
                    .eth_mode = this->slow_dispatch_ ? Eth::IDLE : Eth::RECEIVER,
                    .noc = static_cast<NOC>(erisc_idx),
                    .processor = dm_processor,
                });

            workload.add_program(device_range, std::move(program));
            this->RunProgram(mesh_device, workload);
        }
    }
}

TEST_F(MeshDispatchFixture, TensixTestInitLocalMemory) {
    // This test will hang/assert if there is a failure

    auto mesh_device = devices_[0];
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    CoreCoord core = {0, 0};
    // Two builds of the kernel, with different data, run in turn. The kernel spoils its variables at
    // the end of a run, and the other build's data is in the same memory in between: a run passes
    // only if its data is set up afresh before it.
    std::array<distributed::MeshWorkload, 2> workloads;
    for (uint32_t variant = 0; variant < workloads.size(); variant++) {
        workloads[variant].add_program(device_range, make_local_memory_program(*mesh_device, core, variant));
    }
    for (uint32_t run = 0; run < 2 * workloads.size(); run++) {
        this->RunProgram(mesh_device, workloads[run % workloads.size()]);
    }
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

TEST_F(MeshDispatchFixture, EthTestInitLocalMemory) {
    if (devices_[0]->ethernet_cores().empty()) {
        GTEST_SKIP() << "the device has no ethernet cores";
    }
    // This test will hang/assert if there is a failure

    if (not this->slow_dispatch_) {
        log_warning(tt::LogTest, "Skipping fast dispatch test until active eth memory map is fixed");
        return;
    }

    auto mesh_device = devices_[0];
    auto* device = mesh_device->impl().get_devices()[0];
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // TODO: tweak when FD supports idle eth
    const bool is_idle_eth = this->slow_dispatch_;
    const auto& eth_cores =
        is_idle_eth ? device->get_inactive_ethernet_cores() : device->get_active_ethernet_cores(true);

    if (eth_cores.empty()) {
        log_info(
            tt::LogTest,
            "No {} ethernet cores found on device {}, skipping",
            this->slow_dispatch_ ? "idle" : "active",
            device->id());
        return;
    }

    auto erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(
        tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);
    if (is_idle_eth) {
        erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(
            tt::tt_metal::HalProgrammableCoreType::IDLE_ETH);
    }
    for (uint32_t erisc_idx = 0; erisc_idx < erisc_count; erisc_idx++) {
        DataMovementProcessor dm_processor = static_cast<DataMovementProcessor>(erisc_idx);
        CoreCoord eth_core = *eth_cores.begin();
        log_info(
            tt::LogTest,
            "Adding {} ethernet DM{} {}",
            this->slow_dispatch_ ? "idle" : "active",
            erisc_idx,
            eth_core.str());
        distributed::MeshWorkload workload;
        Program program = CreateProgram(*mesh_device);
        CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/local_mem.cpp",
            eth_core,
            tt::tt_metal::EthernetConfig{
                .eth_mode = this->slow_dispatch_ ? Eth::IDLE : Eth::RECEIVER,
                .noc = static_cast<NOC>(erisc_idx),
                .processor = dm_processor});

        workload.add_program(device_range, std::move(program));
        // Twice: the kernel spoils its variables at the end of a run.
        this->RunProgram(mesh_device, workload);
        this->RunProgram(mesh_device, workload);
    }
}

TEST_F(MeshDispatchFixture, TensixActiveEthTestSemaphores) {
    if (devices_[0]->ethernet_cores().empty()) {
        GTEST_SKIP() << "the device has no ethernet cores";
    }
    if (not this->slow_dispatch_) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }
    test_sems_across_core_types(this, this->devices_, true);
}

TEST_F(MeshDispatchFixture, TensixIdleEthTestSemaphores) {
    if (devices_[0]->ethernet_cores().empty()) {
        GTEST_SKIP() << "the device has no ethernet cores";
    }
    if (not this->slow_dispatch_) {
        GTEST_SKIP();
    }

    test_sems_across_core_types(this, this->devices_, false);
}

// This test was written to cover issue #12738 (CBs for workers showing up on
// active eth cores)
TEST_F(MeshDispatchFixture, TensixActiveEthTestCBsAcrossDifferentCoreTypes) {
    if (devices_[0]->ethernet_cores().empty()) {
        GTEST_SKIP() << "the device has no ethernet cores";
    }
    if (not this->slow_dispatch_) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }
    uint32_t intermediate_cb = 24;
    uint32_t out_cb = 16;
    std::map<uint8_t, tt::DataFormat> intermediate_and_out_data_format_spec = {
        {intermediate_cb, tt::DataFormat::Float16_b}, {out_cb, tt::DataFormat::Float16_b}};
    uint32_t num_bytes_for_df = 2;
    uint32_t single_tile_size = num_bytes_for_df * 1024;
    uint32_t num_tiles = 2;
    uint32_t cb_size = num_tiles * single_tile_size;

    uint32_t cb_config_buffer_size = max_dfbs_ * UINT32_WORDS_PER_LOCAL_CIRCULAR_BUFFER_CONFIG * sizeof(uint32_t);

    for (const auto& mesh_device : devices_) {
        auto* device = mesh_device->impl().get_devices()[0];

        CoreCoord worker_grid_size = mesh_device->compute_with_storage_grid_size();
        bool found_overlapping_core = false;
        CoreCoord core_coord;
        for (const auto& eth_core : device->get_active_ethernet_cores(true)) {
            if (eth_core.x < worker_grid_size.x && eth_core.y < worker_grid_size.y) {
                core_coord = eth_core;
                found_overlapping_core = true;
                break;
            }
        }

        if (not found_overlapping_core) {
            log_info(tt::LogTest, "No core overlaps worker and eth core ranges, skipping");
            return;
        }

        const auto erisc_count = tt::tt_metal::MetalContext::instance().hal().get_num_risc_processors(
            tt::tt_metal::HalProgrammableCoreType::ACTIVE_ETH);

        for (uint32_t erisc_idx = 0; erisc_idx < erisc_count; erisc_idx++) {
            log_info(tt::LogTest, "Test active ethernet DM{}", erisc_idx);
            DataMovementProcessor dm_processor = static_cast<DataMovementProcessor>(erisc_idx);
            distributed::MeshWorkload workload;

            auto zero_coord = distributed::MeshCoordinate(0, 0);
            auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
            Program program = CreateProgram(*mesh_device);

            CircularBufferConfig cb_config = CircularBufferConfig(cb_size, intermediate_and_out_data_format_spec)
                                                 .set_page_size(intermediate_cb, single_tile_size)
                                                 .set_page_size(out_cb, single_tile_size);
            CreateCircularBuffer(program, core_coord, cb_config);

            CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
                core_coord,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default});

            CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
                core_coord,
                DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default});

            CreateKernel(
                program,
                "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
                core_coord,
                EthernetConfig{
                    .eth_mode = Eth::RECEIVER, .noc = static_cast<NOC>(erisc_idx), .processor = dm_processor});

            workload.add_program(device_range, std::move(program));
            this->RunProgram(mesh_device, workload);

            auto& program_ = workload.get_programs().at(device_range);

            vector<uint32_t> cb_config_vector;

            this->RunProgram(mesh_device, workload);

            // ETH core doesn't have CB
            EXPECT_TRUE(program_.impl().get_cb_size(device, core_coord, CoreType::ETH) == 0);

            // Skip L1 readback validation for mock devices (L1 memory not populated)
            if (tt::tt_metal::MetalContext::instance().get_cluster().get_target_device_type() !=
                tt::TargetDevice::Mock) {
                slow_dispatch::ReadFromL1(
                    *mesh_device,
                    core_coord,
                    program_.impl().get_cb_base_addr(device, core_coord, CoreType::WORKER),
                    cb_config_buffer_size,
                    cb_config_vector);

                uint32_t cb_addr = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
                uint32_t intermediate_index = intermediate_cb * sizeof(uint32_t);

                EXPECT_EQ(cb_config_vector.at(intermediate_index), cb_addr);
                EXPECT_EQ(cb_config_vector.at(intermediate_index + 1), cb_size);
                EXPECT_EQ(cb_config_vector.at(intermediate_index + 2), num_tiles);

                uint32_t out_index = out_cb * sizeof(uint32_t);
                EXPECT_EQ(cb_config_vector.at(out_index), cb_addr);
                EXPECT_EQ(cb_config_vector.at(out_index + 1), cb_size);
                EXPECT_EQ(cb_config_vector.at(out_index + 2), num_tiles);
            }
        }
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

TEST_F(MeshDispatchFixture, TensixCircularBufferInitFunction) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "legacy circular buffers are not usable on Quasar: legacy kernels are rejected and Metal 2.0 "
                        "programs take DFBs";
    }
    for (const auto& mesh_device : devices_) {
        for (bool use_assembly : {true, false}) {
            // mask_high only applies to architectures supporting more than 32 circular buffers
            for (auto [mask_low, mask_high] :
                 {std::make_pair(0xffffffffu, 0xffffffffu), std::make_pair(0xaaaaaaaau, 0xaaaaaaaau)}) {
                CoreCoord core{0, 0};
                distributed::MeshWorkload workload;
                auto zero_coord = distributed::MeshCoordinate(0, 0);
                auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
                Program program = CreateProgram(*mesh_device);

                std::map<std::string, std::string> defines;
                if (!use_assembly) {
                    defines["DISABLE_CB_ASSEMBLY"] = "1";
                }
                KernelHandle kernel = CreateKernel(
                    program,
                    "tests/tt_metal/tt_metal/test_kernels/misc/circular_buffer/cb_init.cpp",
                    core,
                    DataMovementConfig{
                        .processor = DataMovementProcessor::RISCV_1,
                        .noc = NOC::RISCV_1_default,
                        .defines = defines,
                        .opt_level = KernelBuildOptLevel::O2});
                uint32_t l1_unreserved_base = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
                std::vector<uint32_t> runtime_args{mask_low, mask_high, l1_unreserved_base};
                SetRuntimeArgs(program, kernel, core, runtime_args);
                workload.add_program(device_range, std::move(program));
                this->RunProgram(mesh_device, workload);
            }
        }
    }
}

TEST_F(MeshDispatchFixture, TensixTestCreateCircularBufferOnOutOfRangeCores) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "legacy circular buffers are not usable on Quasar: legacy kernels are rejected and Metal 2.0 "
                        "programs take DFBs";
    }
    for (auto& device : devices_) {
        auto& cq = device->mesh_command_queue(0);
        distributed::MeshWorkload workload;
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        Program program = CreateProgram(*device);
        workload.add_program(device_range, std::move(program));
        auto& program_ = workload.get_programs().at(device_range);

        auto grid_size = device->compute_with_storage_grid_size();
        CoreRange cr({0, 0}, {grid_size.x, grid_size.y - 1});
        CoreRangeSet cr_set({cr});

        uint32_t page_size = tt::tile_size(tt::DataFormat::Float16_b);
        CircularBufferConfig config =
            CircularBufferConfig(page_size, {{0, tt::DataFormat::Float16_b}}).set_page_size(0, page_size);
        CreateCircularBuffer(program_, cr_set, config);

        EXPECT_ANY_THROW(distributed::EnqueueMeshWorkload(cq, workload, false));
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
